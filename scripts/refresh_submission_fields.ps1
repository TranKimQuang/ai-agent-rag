param(
    [Parameter(Mandatory = $true)]
    [string]$DocumentPath
)

$resolvedPath = (Resolve-Path -LiteralPath $DocumentPath).Path
$word = $null
$document = $null

try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($resolvedPath)

    $mainTocExists = $false
    foreach ($existingToc in $document.TablesOfContents) {
        $fieldCode = ''
        if ($existingToc.Range.Fields.Count -gt 0) {
            $fieldCode = $existingToc.Range.Fields.Item(1).Code.Text
        }
        if ($fieldCode -match 'TOC' -and $fieldCode -notmatch '\\c') {
            $mainTocExists = $true
            break
        }
    }

    if (-not $mainTocExists) {
        $tocHeading = $null
        $tableListHeading = $null
        foreach ($paragraph in $document.Paragraphs) {
            if ($paragraph.Range.Text.Trim() -like 'M?C L?C') {
                $tocHeading = $paragraph
            }
            elseif ($null -ne $tocHeading -and $paragraph.Range.Text.Trim() -like 'DANH M?C B?NG') {
                $tableListHeading = $paragraph
                break
            }
        }

        if ($null -eq $tocHeading -or $null -eq $tableListHeading) {
            throw 'Table-of-contents boundary headings were not found.'
        }

        $tocRange = $document.Range($tocHeading.Range.End, $tableListHeading.Range.Start)
        $tocRange.Delete() | Out-Null
        $tocRange = $document.Range($tocHeading.Range.End, $tocHeading.Range.End)
        $null = $document.TablesOfContents.Add(
            $tocRange,
            $true,
            1,
            3,
            $false,
            '',
            $true,
            $true,
            '',
            $true,
            $true,
            $true
        )
    }

    foreach ($toc in $document.TablesOfContents) {
        $toc.Update()
    }
    foreach ($tableOfFigures in $document.TablesOfFigures) {
        $tableOfFigures.Update()
    }
    $document.Fields.Update() | Out-Null
    foreach ($section in $document.Sections) {
        foreach ($header in $section.Headers) {
            $header.Range.Fields.Update() | Out-Null
        }
        foreach ($footer in $section.Footers) {
            $footer.Range.Fields.Update() | Out-Null
        }
    }

    $document.Save()
}
finally {
    if ($null -ne $document) {
        $document.Close($false)
    }
    if ($null -ne $word) {
        $word.Quit()
    }
}
