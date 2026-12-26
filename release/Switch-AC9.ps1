# AC9 Cloth Sim / Blender 5.3 for the current Windows user.
# Close Blender first. Restore with .\Switch-AC9.ps1 -Build Original
# The two ZIP files must stay next to this script. -CheckOnly never writes.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Original','Performance')][string]$Build,
    [switch]$CheckOnly,
    [switch]$Rehearsal
)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$packages=@{
    Original=@('ac9_cloth_sim-0.7.0-original.zip','A46A549F700CA44125D55EE344A53C312578281960D4CEF0370B512CA4BBCDDA')
    Performance=@('ac9_cloth_sim-0.7.0+perf.1-windows-x64.zip','36E3C167EDE4372F67FA4D9FFEE503E91571A3AC58BBD57EFA5E47FC4F97A458')
}
$home53=Join-Path $env:APPDATA 'Blender Foundation\Blender\5.3'
if($Rehearsal){ $home53=Join-Path (Split-Path -Parent $PSScriptRoot) 'testenv\package' }
$repo=[IO.Path]::GetFullPath((Join-Path $home53 'extensions\user_default'))
$target=Join-Path $repo 'ac9_cloth_sim'
function Assert-AC9Closed {
    if(!$Rehearsal -and !$CheckOnly -and (Get-Process -Name blender -ErrorAction SilentlyContinue)){
        throw 'Please save your work and close Blender before switching AC9.'
    }
}
function Confirm-AC9Directory([string]$Folder) {
    $item=Get-Item -LiteralPath $Folder -Force
    if(!$item.PSIsContainer -or $item.FullName -ne $Folder -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)){
        throw "Unexpected directory $Folder"
    }
}
function Get-AC9Digest([System.IO.Stream]$Stream){
    try { return [BitConverter]::ToString($sha.ComputeHash($Stream)).Replace('-','') }
    finally { $Stream.Dispose() }
}
function Read-AC9Files {
    $values=@{}
    foreach($item in (Get-ChildItem -LiteralPath $target -Recurse -Force)){
        if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){throw "Unexpected link $($item.FullName)"}
        if($item.PSIsContainer){continue}
        $rel=$item.FullName.Substring($target.Length+1).Replace('\','/')
        if($rel -match '(^|/)__pycache__/[^/]+\.pyc$'){continue}
        $values.Add($rel,(Get-AC9Digest ([IO.File]::OpenRead($item.FullName))))
    }
    return $values
}
function Test-AC9Files($Files,$Expected){
    if($Files.Count -ne $Expected.Count){return $false}
    foreach($key in $Expected.Keys){ if($Files[$key] -ne $Expected[$key]){return $false} }
    return $true
}
Assert-AC9Closed
Confirm-AC9Directory $repo
Confirm-AC9Directory $target
$sha=[Security.Cryptography.SHA256]::Create()
$archives=@{}
$hashes=@{}
$token='.ac9-swap-'+[Guid]::NewGuid().ToString('N')
$stage=Join-Path $repo $token
$created=$false
$clean=$false
try {
    foreach($name in $packages.Keys){
        $path=Join-Path $PSScriptRoot $packages[$name][0]
        if((Get-AC9Digest ([IO.File]::OpenRead($path))) -ne $packages[$name][1]){throw "ZIP checksum mismatch $path"}
        $z=[IO.Compression.ZipFile]::OpenRead($path)
        $archives[$name]=$z
        $files=@{}
        foreach($entry in $z.Entries){
            if(!$entry.Name){continue}
            $rel=$entry.FullName
            if($rel -match '(^|/)\.\.?(/|$)|^[\\/]|[:\\]'){throw "Unexpected ZIP member $rel"}
            $files.Add($rel,(Get-AC9Digest $entry.Open()))
        }
        $hashes[$name]=$files
    }
    $existing=Read-AC9Files
    if(Test-AC9Files $existing $hashes[$Build]){
        Write-Output "AC9 $Build verified ($($existing.Count) files). No changes. $target"
        return
    }
    $from=if($Build -eq 'Original'){'Performance'}else{'Original'}
    if(!(Test-AC9Files $existing $hashes[$from])){
        throw 'Unrecognized AC9 version or local edits. No changes were made.'
    }
    if($CheckOnly){throw "AC9 $from is installed. Expected $Build. No changes were made."}
    $changes=@($hashes.Performance.Keys | Where-Object { $hashes.Performance[$_] -ne $hashes.Original[$_] } | Sort-Object)
    if($changes.Count -ne 29){throw 'Unexpected number of changed files'}
    if(Test-Path -LiteralPath $stage){throw 'Staging directory already exists'}
    $null=New-Item -ItemType Directory -Path $stage
    $created=$true
    $clean=$true
    Confirm-AC9Directory $stage
    foreach($rel in $changes){
        if(!$hashes[$Build].ContainsKey($rel)){continue}
        $incoming=Join-Path $stage "incoming\$rel"
        $null=[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($incoming))
        $entry=$archives[$Build].GetEntry($rel)
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$incoming,$false)
        if((Get-AC9Digest ([IO.File]::OpenRead($incoming))) -ne $hashes[$Build][$rel]){throw "Extraction failed $rel"}
    }
    Assert-AC9Closed
    $saved=[Collections.Generic.List[string]]::new()
    $installed=[Collections.Generic.List[string]]::new()
    $clean=$false
    try {
        foreach($rel in $changes){
            $dest=Join-Path $target $rel
            $old=Join-Path $stage "previous\$rel"
            if($existing.ContainsKey($rel)){
                if((Get-AC9Digest ([IO.File]::OpenRead($dest))) -ne $existing[$rel]){throw "AC9 changed during update $rel"}
                $null=[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($old))
                Move-Item -LiteralPath $dest -Destination $old
                $saved.Add($rel)
            }
            if($hashes[$Build].ContainsKey($rel)){
                $null=[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
                Move-Item -LiteralPath (Join-Path $stage "incoming\$rel") -Destination $dest
                $installed.Add($rel)
            }
        }
        if(!(Test-AC9Files (Read-AC9Files) $hashes[$Build])){throw 'AC9 verification failed'}
        $clean=$true
        Write-Output "AC9 $from -> $Build. Verified $($hashes[$Build].Count) files. $target"
    } catch {
        $problem=$_
        Write-Warning "Reverting AC9 after failure. Staged copies at $stage"
        foreach($rel in $installed){Move-Item -LiteralPath (Join-Path $target $rel) -Destination (Join-Path $stage "incoming\$rel")}
        foreach($rel in $saved){Move-Item -LiteralPath (Join-Path $stage "previous\$rel") -Destination (Join-Path $target $rel)}
        if(!(Test-AC9Files (Read-AC9Files) $existing)){throw "Recovery needs attention. Preserve $stage"}
        $clean=$true
        throw $problem
    }
} finally {
    foreach($archive in $archives.Values){$archive.Dispose()}
    $sha.Dispose()
    if($created -and $clean){
        Confirm-AC9Directory $stage
        $absolute=(Resolve-Path -LiteralPath $stage).Path
        if($absolute -ne $stage -or [IO.Path]::GetDirectoryName($absolute) -ne $repo -or [IO.Path]::GetFileName($absolute) -ne $token){
            throw "Unexpected staging location $absolute"
        }
        if(Get-ChildItem -LiteralPath $absolute -Force -Recurse -Attributes ReparsePoint){throw "Unexpected link in $absolute"}
        Remove-Item -LiteralPath $absolute -Recurse -Force
    }
}
