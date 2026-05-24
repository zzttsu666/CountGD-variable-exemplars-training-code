# Push this repo to a new GitHub repository.
# Prerequisites: git installed; GitHub account; create empty repo on GitHub first.
#
# Usage (PowerShell):
#   $env:GITHUB_USER = "YourGitHubUsername"
#   $env:REPO_NAME = "CountGD-variable-exemplars"   # optional
#   .\push_to_github.ps1

$ErrorActionPreference = "Stop"
$GITHUB_USER = $env:GITHUB_USER
if (-not $GITHUB_USER) {
    Write-Host "Set your GitHub username: `$env:GITHUB_USER = 'YourUsername'"
    exit 1
}
$REPO_NAME = if ($env:REPO_NAME) { $env:REPO_NAME } else { "CountGD-variable-exemplars" }
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$remoteUrl = "https://github.com/${GITHUB_USER}/${REPO_NAME}.git"
if (git remote get-url origin 2>$null) {
    git remote set-url origin $remoteUrl
} else {
    git remote add origin $remoteUrl
}

Write-Host ""
Write-Host "Create an EMPTY repo (no README/license) if you have not yet:"
Write-Host "  https://github.com/new  ->  name: $REPO_NAME"
Write-Host "  Remote will be: $remoteUrl"
Write-Host ""
Read-Host "Press Enter after the empty repo exists"

git push -u origin main
Write-Host "Done: https://github.com/${GITHUB_USER}/${REPO_NAME}"
