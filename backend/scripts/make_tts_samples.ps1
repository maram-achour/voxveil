# Génère des échantillons de parole SYNTHÉTIQUES (voix Windows SAPI) avec leur texte exact.
# Ils servent aux tests d'intégration : aucune voix réelle, aucun téléchargement.
# Usage : powershell -ExecutionPolicy Bypass -File scripts\make_tts_samples.ps1

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$out = Join-Path $PSScriptRoot "..\..\data\samples\synthetic"
New-Item -ItemType Directory -Force $out | Out-Null

$samples = @(
    @{ id = "hortense_1"; voice = "Microsoft Hortense Desktop"; text = "Le traitement du signal audio permet de transformer une voix tout en gardant le sens des phrases prononcées." },
    @{ id = "hortense_2"; voice = "Microsoft Hortense Desktop"; text = "Ce matin, nous avons enregistré plusieurs phrases afin de mesurer la qualité de la transcription automatique." },
    @{ id = "hortense_3"; voice = "Microsoft Hortense Desktop"; text = "La réunion commencera à dix heures dans la salle du laboratoire, au deuxième étage du bâtiment." },
    @{ id = "zira_1";     voice = "Microsoft Zira Desktop";     text = "Speech processing lets us change the voice of a speaker while keeping the meaning of every sentence." },
    @{ id = "zira_2";     voice = "Microsoft Zira Desktop";     text = "This morning we recorded several sentences in order to measure the quality of automatic transcription." }
)

$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$meta = @()
foreach ($s in $samples) {
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SelectVoice($s.voice)
    $path = Join-Path $out ($s.id + ".wav")
    $synth.SetOutputToWaveFile($path, $format)
    $synth.Speak($s.text)
    $synth.Dispose()
    $meta += [ordered]@{ id = $s.id; file = ($s.id + ".wav"); voice = $s.voice; text = $s.text; synthetic = $true }
    Write-Output "écrit : $path"
}
$json = ConvertTo-Json -InputObject $meta -Depth 3
[System.IO.File]::WriteAllText((Join-Path $out "samples.json"), $json, (New-Object System.Text.UTF8Encoding($false)))
