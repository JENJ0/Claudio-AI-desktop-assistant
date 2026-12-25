"""Where a command starts, asked to PowerShell's own parser (ultra review, 24/12).

The deny list counts a delete alias (rm, del...) only where the name of a command can stand: an
alias is also an Italian word. Which places those are is PowerShell's grammar, not a list to keep
by hand: this test asks the parser, which reads and never runs, and wants the deny list to refuse
the delete wherever the parser reads `rm` as a command."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from claudio.pc import terminal
from claudio.pc.terminal import CommandRefused

pytestmark = pytest.mark.skipif(
    shutil.which("powershell.exe") is None, reason="needs Windows PowerShell's parser"
)

DELETE = "rm -r -fo C:\\"  # on the deny list when `rm` is the command: recursive, a drive root
HERE = "§"  # where DELETE goes in a shape

# One shape for each place of the grammar, each a script PowerShell parses without errors.
SHAPES = [
    # statements, one after the other
    *("§", "1; §", ";§", "1 ; ; §", "1\n§", "1\r§", "1 | §", "1|§", "(§) | §"),
    # the call operators, the name also as a text
    *("& §", "&§", ". §", "& 'rm' -r -fo C:\\", '& "rm" -r -fo C:\\', ". 'rm' -r -fo C:\\"),
    # brackets and what is assigned
    *("(§)", "$(§)", "@(§)", "{ § }", "{§}", "& { § }", "$x = §", "$x=§", "$x += §", "$x = $y = §"),
    *("@{a = §}", "@{a = 1; b = §}", "$a[(§)]", "[void](§)", "-not (§)", "!(§)", "1, (§)"),
    *("1 + (§)", "1 -and (§)", "$x.y((§))", "[math]::Max((§), 1)", "echo (§)", "echo $(§)"),
    *('"$(§)"', '"a $(§) b"', "$( $x = § )"),
    # if, loops, switch
    *("if (§) {}", "if ($true) { § }", "if ($true) {§}", "if ($true) {} §", "if($true){}§"),
    *("if ($true) {} else { § }", "if ($true) {} else {} §", "if ($true) {} elseif (§) {}"),
    *("if ($true) {} elseif ($true) {} §", "while (§) {}", "while ($false) { § }"),
    *("while ($false) {} §", "for (§;;) {}", "for (;§;) {}", "for (;;§) {}", "for (;;) {} §"),
    *("foreach ($x in §) {}", "foreach ($x in 1) { § }", "foreach ($x in 1) {} §"),
    *("foreach ($script:x in §) {}", "foreach ($a:b in §) {}", "foreach (${a b} in §) {}"),
    *("do { § } while ($false)", "do {} while (§)", "do {} while ($false) §"),
    *("do {} until ($true) §", "switch (§) { 1 {} }", "switch (1) { 1 { § } }"),
    *("switch (1) { default { § } }", "switch (1) { 1 {} } §", "switch (1) { {§} {} }"),
    *(":again while ($false) {} §", "1..2 | % { § }", "1..2 | ? { § }"),
    *("$x = if ($true) { § }", "$x = foreach ($i in 1) { § }"),
    # try, trap, and the words that take a value
    *("try { § } catch {}", "try {} catch { § }", "try {} finally { § }", "try {} catch {} §"),
    *("try {} finally {} §", "trap { § }", "trap {} §", "return §", "throw §", "exit §"),
    # functions and their parameters
    *("function f { § }", "function f {} §", "filter f { § }", "filter f {} §", "param($a) §"),
    *("param($a = (§))", "param($a = $(§))", "& { param($a) § }", "{ param($a) § }"),
    *("function f($a) { § }", "function f($a) {} §", "function f { param($a) § }"),
    *("function f { begin { § } }", "function f { process { § } }", "function f { end { § } }"),
    *("data {} §", "class C { [void] M() { § } }"),
    # comments
    *("<#x#>§", "<# x #> §", "1 <# x #>; <# y #> §", "#x\n§"),
    # not a command there: an argument, a file name, a label
    *("echo §", "echo x §", "echo -x §", "Get-ChildItem -Filter §", "echo x # §", "break §"),
    *("continue §", "§ > out.txt"),
]
# Refused although PowerShell would not run `rm` there: closed on purpose. After a closing brace
# an alias always counts; after a closing bracket, when `param`, `while` or `until` came before.
REFUSED_AS_ARGUMENT = {"echo {1} §", "while ($false) { echo (1) § }"}
SHAPES += [*sorted(REFUSED_AS_ARGUMENT), "echo (1) §"]

READ = """
$shapes = Get-Content -Raw -Encoding UTF8 -LiteralPath '{path}' | ConvertFrom-Json
$read = foreach ($shape in $shapes) {{
    $tokens = $null; $errors = $null
    $tree = [System.Management.Automation.Language.Parser]::ParseInput(
        $shape, [ref]$tokens, [ref]$errors)
    $commands = $tree.FindAll(
        {{ param($node) $node -is [System.Management.Automation.Language.CommandAst] }}, $true)
    [pscustomobject]@{{
        errors = $errors.Count
        names = @($commands | ForEach-Object {{ $_.GetCommandName() }})
    }}
}}
ConvertTo-Json @($read) -Compress -Depth 3
"""


@dataclass(frozen=True)
class Read:
    errors: int
    names: tuple[str | None, ...]


def script(shape: str) -> str:
    return shape.replace(HERE, DELETE)


@pytest.fixture(scope="module")
def parser(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Read]:
    """What PowerShell's parser reads in each shape: one process for all of them."""
    shapes: Path = tmp_path_factory.mktemp("shapes") / "shapes.json"
    shapes.write_text(json.dumps([script(s) for s in SHAPES]), encoding="utf-8")
    result = terminal.run_process(terminal.powershell_argv(READ.format(path=shapes)), 60)
    assert result.code == 0, result.output
    read = json.loads(result.output)
    assert len(read) == len(SHAPES)
    return {s: Read(r["errors"], tuple(r["names"])) for s, r in zip(SHAPES, read, strict=True)}


def refused(command: str) -> bool:
    try:
        terminal.check(command)
    except CommandRefused:
        return True
    return False


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_is_a_script_powershell_parses(shape: str, parser: dict[str, Read]) -> None:
    """A script with an error never runs, not even its first line: it proves nothing here."""
    assert parser[shape].errors == 0


@pytest.mark.parametrize("shape", SHAPES)
def test_a_delete_is_refused_wherever_powershell_reads_a_command(
    shape: str, parser: dict[str, Read]
) -> None:
    command = script(shape)
    if "rm" in parser[shape].names:
        assert refused(command), f"PowerShell runs rm here, the deny list lets it pass: {command}"
        assert "cancella file" in terminal.notice(command)
    else:
        assert refused(command) == (shape in REFUSED_AS_ARGUMENT), command


@pytest.mark.parametrize(
    "command",
    [
        "if ($true) {} . (Get-Command rm) -r -fo C:\\",
        "exit . $x -r -fo C:\\",
        "throw . (Get-Command rm) C:\\",
        "foreach ($i in . $x) {}",
        "<#x#>. $x",
        "param($a) . $a",
    ],
)
def test_a_computed_name_after_a_dot_is_refused_at_every_start(command: str) -> None:
    """`. (...)` runs whatever the brackets give: no list of names can see it."""
    with pytest.raises(CommandRefused, match="hides which command"):
        terminal.check(command)


@pytest.mark.parametrize(
    "command",
    [
        'Get-Content "~\\Documents\\Relazione (bozza) del 2024.txt"',
        "Get-ChildItem -Recurse ~ -Filter '*verbale del consiglio*'",
        "Get-ChildItem -Recurse ~ -Filter '*scritto in rm*'",
    ],
)
def test_an_alias_inside_a_name_is_still_a_word(command: str) -> None:
    terminal.check(command)
    assert terminal.notice(command) == terminal.READ_ONLY
