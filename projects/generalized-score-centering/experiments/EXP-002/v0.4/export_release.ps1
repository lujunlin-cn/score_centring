param([Parameter(Mandatory)][string]$Destination)
$ErrorActionPreference = 'Stop'
$sha = git rev-parse --verify 'HEAD^{commit}'
if ($LASTEXITCODE -ne 0) { throw 'Cannot read Git commit' }
$prefix = git rev-parse --show-prefix
if (-not $prefix.EndsWith('EXP-002/v0.4/')) { throw 'Run in the v0.4 directory' }
$output = New-Item -ItemType Directory -Path $Destination
$files = @('code', 'spec_v0_4.md', 'protocol_freeze.md', 'device_plan_2x4.json',
           'launch_2x4_preflight.sh', 'launch_experiment.sh')
$fixtures = @('device_plan_8card.json', 'launch_8card_preflight.sh', 'verified_posttrained.tar.gz')
git -c core.autocrlf=false archive --format=tar --output="$output/source.tar" $sha -- $files $fixtures
if ($LASTEXITCODE -ne 0) { throw 'Git export failed' }
tar -xf "$output/source.tar" -C $output
if ($LASTEXITCODE -ne 0) { throw 'Invalid Git archive' }
$checksums = [ordered]@{}
foreach ($path in $files) {
    foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $output $path) -File -Recurse)) {
        $key = [IO.Path]::GetRelativePath($output.FullName, $file.FullName).Replace('\','/')
        $blob = git rev-parse "${sha}:${prefix}${key}"
        if ((git hash-object --no-filters $file.FullName) -ne $blob) { throw "Git blob mismatch for $key" }
        $checksums[$key] = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}
$release = [ordered]@{commit=$sha; files=$checksums}
$release | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$output/release.json" -Encoding utf8NoBOM
tar -czf "$output/deploy.tar.gz" -C $output release.json @files
if ($LASTEXITCODE -ne 0) { throw 'Failed to package source' }
Get-FileHash "$output/deploy.tar.gz", "$output/release.json" | Format-List
