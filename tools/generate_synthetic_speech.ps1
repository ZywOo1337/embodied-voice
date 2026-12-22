param([string]$OutputDirectory = (Join-Path $PSScriptRoot '..\data\speech_fixtures.synthetic'))
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$prototypeOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath (Join-Path $prototypeOutput 'manifest.json')) {
    throw 'Synthetic fixture manifest already exists; choose a new output directory.'
}
[System.IO.Directory]::CreateDirectory($prototypeOutput) | Out-Null
$prototypeItems = @(
    @{id='s01';text='按机器人视角把蓝色棋子放到右上角。';domain='board'},
    @{id='s02';text='按机器人视角把蓝色棋子放到左下角。';domain='board'},
    @{id='s03';text='把蓝色物体都放左区，黄色保持原位。';domain='sorting'},
    @{id='s04';text='黄色物体不要动。';domain='sorting'},
    @{id='s05';text='请放到第一行第三列。';domain='board'},
    @{id='s06';text='不是左边，是右边。';domain='sorting'},
    @{id='s07';text='按照我的方向，放到右上角。';domain='board'},
    @{id='s08';text='蓝色都放左边，黄色不要移动。';domain='sorting'}
)
$prototypeSynth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $prototypeVoice = $prototypeSynth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN' } | Select-Object -First 1
    if (-not $prototypeVoice) { throw 'No installed zh-CN System.Speech voice.' }
    $prototypeSynth.SelectVoice($prototypeVoice.VoiceInfo.Name)
    $prototypeFormat = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    $prototypeRecords = @()
    foreach ($prototypeItem in $prototypeItems) {
        $prototypePath = Join-Path $prototypeOutput ($prototypeItem.id + '.wav')
        if (Test-Path -LiteralPath $prototypePath) { throw "Output already exists: $prototypePath" }
        $prototypeSynth.SetOutputToWaveFile($prototypePath, $prototypeFormat)
        $prototypeSynth.Speak($prototypeItem.text)
        $prototypeSynth.SetOutputToNull()
        $prototypeRecords += [PSCustomObject]@{id=$prototypeItem.id; wav_path=$prototypePath; reference_text=$prototypeItem.text; domain=$prototypeItem.domain; source='synthetic'; tts_engine='Windows System.Speech'; voice=$prototypeVoice.VoiceInfo.Name}
    }
    $prototypePayload = @{synthetic=$true; no_microphone_used=$true; no_playback_used=$true; records=$prototypeRecords}
    [System.IO.File]::WriteAllText((Join-Path $prototypeOutput 'manifest.json'), ($prototypePayload | ConvertTo-Json -Depth 6), [System.Text.UTF8Encoding]::new($false))
    Write-Output "Generated $($prototypeRecords.Count) explicitly synthetic WAV files at $prototypeOutput"
} finally {
    $prototypeSynth.Dispose()
}
