"""The start script inside the AWS template, run against stand-in commands.

The template cannot be deployed from a test, but the script it installs is plain
shell: it is rendered the way CloudFormation would and run with `aws`, `docker`,
`mount` and friends replaced by small recorders. The settings check it performs
before replacing the container is the real ``xiaobrain settings``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import yaml
from fakes.micloud import FakeMiCloud

from xiaobrain.config import Settings
from xiaobrain.speaker.xiaomi import XiaomiSpeaker

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "deploy" / "aws" / "template.yaml"
IMAGE = "123456789012.dkr.ecr.eu-west-2.amazonaws.com/xiaobrain:latest"

STAND_INS = {
    # Answers only a call made the way the real service needs it: the region,
    # the path of the parameters, decryption, and JSON so that values with
    # line breaks survive.
    "aws": """
        echo "aws $1 $2" >> "$LOG"
        want() { case " $ARGS " in *" $1 "*) ;; *) echo "aws: missing $1" >&2; exit 2;; esac; }
        ARGS="$*"
        want "--region eu-west-2"
        case "$1 $2" in
          "ssm get-parameters-by-path")
            want "--path /xiaobrain"; want "--with-decryption"; want "--output json"
            if [ -e "$CTL/ssm-down" ]; then echo "ThrottlingException" >&2; exit 254; fi
            cat "$CTL/parameters.json"
            if [ -e "$CTL/ssm-cut-off" ]; then exit 255; fi;;
          "ecr get-login-password") echo "ecr-password";;
          *) echo "aws: unexpected call" >&2; exit 2;;
        esac
    """,
    "docker": """
        echo "docker $*" >> "$LOG"
        case "$1" in
          login)  # the password comes on standard input, never as an argument
            [ "$(cat)" = "ecr-password" ] && [ "$2 $3 $4" = "--username AWS --password-stdin" ] ||
              { echo "docker login: not used as expected" >&2; exit 1; };;
          start) [ -e "$CTL/container" ] || exit 1; echo "old container started" >> "$LOG";;
          rm) rm -f "$CTL/container";;
          run)
            if [ "$2" = "--rm" ]; then  # the check before the swap, for real
              shift $(( $# - 2 ))
              cd "$ROOT" && exec "$PY" -m xiaobrain "$@"
            fi
            names=()
            while [ $# -gt 0 ]; do
              if [ "$1" = "-e" ]; then names+=("$2"); shift; fi
              shift
            done
            "$PY" -c 'import json, os, sys
names = sys.argv[1:]
with open(os.environ["CTL"] + "/container-env.json", "w") as out:
    json.dump({name: os.environ[name] for name in names}, out)' "${names[@]}"
            touch "$CTL/container";;
        esac
    """,
    "mountpoint": '[ -e "$CTL/mounted" ]',
    "blkid": """
        [ -e "$CTL/formatted" ] || exit 2
        if [ "$1" = "-s" ]; then echo "1c0ffee0-data-disk"; fi
    """,
    "mkfs": 'echo "mkfs $*" >> "$LOG"; touch "$CTL/formatted"',
    "mount": """
        echo "mount" >> "$LOG"
        if [ -e "$CTL/mount-fails" ]; then echo "mount: wrong fs type" >&2; exit 32; fi
        [ -d "$2" ] || { echo "mount: $2: mount point does not exist." >&2; exit 32; }
        touch "$CTL/mounted"
    """,
    "sleep": 'echo "sleep $1" >> "$CTL/sleeps"',
}


class _Template(yaml.SafeLoader):
    """Reads `!Sub`, `!Ref` and the other short forms as plain mappings."""


def _short_form(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {("Ref" if suffix == "Ref" else "Fn::" + suffix): value}


_Template.add_multi_constructor("!", _short_form)


def user_data() -> str:
    """The instance's user data after `Fn::Sub`, as the machine receives it."""
    with TEMPLATE.open(encoding="utf-8") as source:
        template = yaml.load(source, Loader=_Template)
    text = template["Resources"]["Instance"]["Properties"]["UserData"]["Fn::Base64"][
        "Fn::Sub"
    ]
    values = {
        "AWS::Region": "eu-west-2",
        "ImageUri": IMAGE,
        "ParameterPrefix": "/xiaobrain",
    }

    def substitute(match: re.Match) -> str:
        name = match.group(1)
        # `${!x}` is how a literal `${x}` is written; anything else must be a
        # parameter, or CloudFormation rejects the template.
        return "${" + name[1:] + "}" if name.startswith("!") else values[name]

    return re.sub(r"\$\{([^}]*)\}", substitute, text)


def here_document(text: str, opening: str, closing: str) -> str:
    return text.split(opening + "\n", 1)[1].split("\n" + closing + "\n", 1)[0] + "\n"


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class StartScript(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ctl = self.dir / "ctl"
        self.ctl.mkdir()
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        for name, body in STAND_INS.items():
            path = bin_dir / name
            path.write_text("#!/bin/bash\n" + body + "\n", encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        script = here_document(
            user_data(), "cat > /usr/local/bin/xiaobrain-start <<'SCRIPT'", "SCRIPT"
        )
        # Only these three paths differ from what runs on the instance.
        script = re.sub(r"(?m)^DATA=.*$", f"DATA={self.ctl}/data", script)
        script = re.sub(r"(?m)^DISK=.*$", f"DISK={self.ctl}/disk", script)
        script = re.sub(r"(?m)^FSTAB=.*$", f"FSTAB={self.ctl}/fstab", script)
        (self.ctl / "fstab").write_text("UUID=root-disk / xfs defaults 0 0\n")
        self.script = self.dir / "xiaobrain-start"
        self.script.write_text(script, encoding="utf-8")
        (self.ctl / "disk").touch()  # the data disk is attached
        self.parameters(
            ANTHROPIC_API_KEY="sk-ant-test-key\n",
            XIAOBRAIN_TIMEZONE="Asia/Shanghai",
        )

    def parameters(self, **values: str) -> None:
        listed = [
            {"Name": f"/xiaobrain/{name}", "Value": value}
            for name, value in values.items()
        ]
        (self.ctl / "parameters.json").write_text(
            json.dumps({"Parameters": listed}, ensure_ascii=False), encoding="utf-8"
        )

    def start(self) -> tuple[int, list[str], str]:
        """Run the script once: exit code, what it called, what it printed."""
        log = self.dir / "log"
        log.write_text("")
        (self.dir / "tmp").mkdir(exist_ok=True)
        environment = {
            "PATH": f"{self.dir / 'bin'}:/usr/bin:/bin",
            "HOME": str(self.dir),
            "TMPDIR": str(self.dir / "tmp"),
            "CTL": str(self.ctl),
            "LOG": str(log),
            "PY": sys.executable,
            "ROOT": str(ROOT),
        }
        done = subprocess.run(
            ["bash", str(self.script)],
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
        )
        # The settings pass through a file for a moment; it never stays.
        self.assertEqual(list((self.dir / "tmp").iterdir()), [])
        return done.returncode, log.read_text().splitlines(), done.stderr

    def container(self) -> dict[str, str]:
        return json.loads((self.ctl / "container-env.json").read_text())

    def test_the_rendered_script_and_unit_are_well_formed(self):
        rendered = user_data()
        for text in (rendered, self.script.read_text()):
            checked = subprocess.run(
                ["bash", "-n"], input=text, capture_output=True, text=True
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)
        unit = here_document(
            rendered, "cat > /etc/systemd/system/xiaobrain.service <<'UNIT'", "UNIT"
        )
        for line in (
            "After=docker.service network-online.target",
            "Requires=docker.service",
            "Type=oneshot",
            "RemainAfterExit=yes",
            "ExecStart=/usr/local/bin/xiaobrain-start",
            "ExecStop=/usr/bin/docker stop xiaobrain",
            "Wants=network-online.target",
            "Restart=on-failure",
            "RestartSec=60",
        ):
            self.assertIn(line, unit.splitlines())
        # The script can be run, and the unit is known, enabled for the next
        # boot and started now.
        after_unit = rendered.split("\nUNIT\n", 1)[1].split()
        self.assertEqual(
            " ".join(after_unit),
            "systemctl daemon-reload systemctl enable --now xiaobrain",
        )
        self.assertIn("chmod 755 /usr/local/bin/xiaobrain-start\n", rendered)
        # Failures stop the script, also in the middle of a pipeline.
        self.assertIn("set -euo pipefail", self.script.read_text().splitlines())
        # The admin page stays on the instance's loopback.
        self.assertIn("-p 127.0.0.1:8080:8080", self.script.read_text())
        # Docker starts a container again by itself after a crash, so it is
        # made to wait for the data disk; the drop-in is in place before
        # Docker is first started.
        drop_in = here_document(
            rendered,
            "cat > /etc/systemd/system/docker.service.d/xiaobrain-data.conf <<'DROPIN'",
            "DROPIN",
        )
        self.assertEqual(drop_in, "[Unit]\nRequiresMountsFor=/var/lib/xiaobrain\n")
        self.assertLess(
            rendered.index("xiaobrain-data.conf"),
            rendered.index("systemctl enable --now docker"),
        )

    def test_first_boot_formats_mounts_and_starts(self):
        code, calls, errors = self.start()
        self.assertEqual(code, 0, errors)
        self.assertEqual(calls[:2], [f"mkfs -t xfs {self.ctl}/disk", "mount"])
        # The registry is the host in the image's name, and its password is
        # not on a command line.
        registry = IMAGE.split("/", 1)[0]
        self.assertIn(f"docker login --username AWS --password-stdin {registry}", calls)
        self.assertNotIn("ecr-password", "\n".join(calls))
        settings = "-e ANTHROPIC_API_KEY -e XIAOBRAIN_TIMEZONE"
        self.assertEqual(
            calls[-4:],
            [
                f"docker pull {IMAGE}",
                f"docker run --rm {settings} {IMAGE} settings --check",
                "docker rm -f xiaobrain",
                f"docker run -d --name xiaobrain --restart on-failure {settings} "
                "-p 127.0.0.1:8080:8080 "
                f"--mount type=bind,source={self.ctl}/data/store,target=/data {IMAGE}",
            ],
        )
        # From the next boot on the system mounts the disk itself, before
        # Docker starts; without the disk the machine still comes up.
        table = (self.ctl / "fstab").read_text().splitlines()
        mount_line = f"UUID=1c0ffee0-data-disk {self.ctl}/data xfs defaults,nofail 0 2"
        self.assertEqual(table, ["UUID=root-disk / xfs defaults 0 0", mount_line])
        # A disk that was not mounted for once is mounted again without being
        # formatted; a restart of the service does neither, and the line in
        # the table is written once.
        (self.ctl / "mounted").unlink()
        code, calls, _ = self.start()
        self.assertEqual((code, calls[0]), (0, "mount"))
        code, calls, _ = self.start()
        self.assertEqual((code, calls[0]), (0, "aws ssm get-parameters-by-path"))
        self.assertEqual((self.ctl / "fstab").read_text().splitlines(), table)

    def test_the_container_gets_a_directory_that_only_the_disk_has(self):
        # `-v` would create a missing directory, and a container started
        # without the disk would take the empty one for the memory. With
        # `--mount` and a directory below the mount point it cannot start.
        script = self.script.read_text()
        self.assertNotIn(' -v "$DATA"', script)
        self.assertIn('--mount "type=bind,source=$DATA/store,target=/data"', script)
        self.assertEqual(self.start()[0], 0)
        self.assertEqual(
            sorted(p.name for p in (self.ctl / "data").iterdir()), ["store"]
        )

    def test_a_disk_from_an_earlier_layout_keeps_its_data(self):
        # An earlier version of the script gave the container the top of the
        # disk. Its files move into the directory once, with the container
        # that runs on the old layout out of the way first.
        data = self.ctl / "data"
        (data / "transcripts").mkdir(parents=True)
        (data / "lost+found").mkdir()
        (data / "brain.sqlite3").write_text("the household's memory")
        (data / "mi.token").write_text('{"passToken": "p"}')
        # Names a careless move would trip over or leave behind.
        for name in (".hidden", "a name with spaces.md", "-dash.txt"):
            (data / name).write_text(name)
        (data / "transcripts" / "2026-12-24.md").write_text("a day")
        for state in ("formatted", "mounted", "container"):
            (self.ctl / state).touch()
        # A move that was interrupted is picked up where it stopped, and what
        # it already brought over is not replaced by a file of the same name.
        (data / ".store").mkdir()
        (data / ".store" / "memory.md").write_text("notes")
        (data / "memory.md").write_text("written later by something else")
        code, calls, errors = self.start()
        self.assertEqual(code, 0, errors)
        self.assertEqual(calls[0], "docker rm -f xiaobrain")
        self.assertEqual(
            sorted(p.name for p in data.iterdir()), ["lost+found", "memory.md", "store"]
        )
        store = data / "store"
        self.assertEqual(
            sorted(p.name for p in store.iterdir()),
            [
                "-dash.txt",
                ".hidden",
                "a name with spaces.md",
                "brain.sqlite3",
                "memory.md",
                "mi.token",
                "transcripts",
            ],
        )
        self.assertEqual(
            (store / "a name with spaces.md").read_text(), "a name with spaces.md"
        )
        self.assertEqual(
            (store / "brain.sqlite3").read_text(), "the household's memory"
        )
        self.assertEqual((store / "transcripts" / "2026-12-24.md").read_text(), "a day")
        self.assertEqual((store / "memory.md").read_text(), "notes")
        # Done once: the next start moves nothing and removes nothing early.
        (store / "brain.sqlite3").write_text("newer")
        code, calls, _ = self.start()
        self.assertEqual((code, calls[0]), (0, "aws ssm get-parameters-by-path"))
        self.assertEqual((store / "brain.sqlite3").read_text(), "newer")

    def test_values_arrive_exactly_as_stored(self):
        awkward = 'tok\'en "with" $dollar `tick` = and spaces'
        self.parameters(
            ANTHROPIC_API_KEY="sk-ant-test-key\n",  # stored from a file
            XIAOBRAIN_PERSONA="家里有一只猫，叫年糕。\n说话简短一点。",
            XIAOBRAIN_NATIVE_PATTERNS="^(开灯|关灯)$\n音量.{0,4}(大|小)",
            XIAOBRAIN_ADMIN_TOKEN=awkward,
            MI_USER="13800138000",
            MI_PASS="  spaces at both ends  ",  # only the line break goes
            PATH="/nowhere",  # not a setting: must not reach this script either
            Notes="set up in December",
            # Not settings either: a name is taken whole and as it is written.
            xiaobrain_model="lower case",
            MI_USERX="x",
            XXIAOBRAIN_MODEL="x",
            **{"ANTHROPIC_API_KEY.bak": "sk-ant-old-key"},
        )
        code, _, errors = self.start()
        self.assertEqual(code, 0, errors)
        self.assertEqual(
            self.container(),
            {
                "ANTHROPIC_API_KEY": "sk-ant-test-key",
                "XIAOBRAIN_PERSONA": "家里有一只猫，叫年糕。\n说话简短一点。",
                "XIAOBRAIN_NATIVE_PATTERNS": "^(开灯|关灯)$\n音量.{0,4}(大|小)",
                "XIAOBRAIN_ADMIN_TOKEN": awkward,
                "MI_USER": "13800138000",
                "MI_PASS": "  spaces at both ends  ",
            },
        )
        for skipped in (
            "PATH",
            "Notes",
            "xiaobrain_model",
            "MI_USERX",
            "XXIAOBRAIN_MODEL",
            "ANTHROPIC_API_KEY.bak",
        ):
            self.assertIn(f"Skipping /xiaobrain/{skipped} ", errors)

    def test_a_mistake_in_a_setting_keeps_the_old_container(self):
        self.assertEqual(self.start()[0], 0)
        self.parameters(XIAOBRAIN_TIMEZONE="Asia/Beijing")
        code, calls, errors = self.start()
        self.assertEqual(code, 1)
        self.assertIn("Settings problem: timezone 'Asia/Beijing'", errors)
        self.assertEqual(
            calls[-2:], ["docker start xiaobrain", "old container started"]
        )
        self.assertNotIn("docker rm -f xiaobrain", calls)
        self.assertEqual(self.container()["XIAOBRAIN_TIMEZONE"], "Asia/Shanghai")

    def test_what_would_not_start_does_not_replace_what_runs(self):
        # Things the settings themselves do not show: the model key stored
        # under a wrong name, and a login secret cut short on its way.
        self.assertEqual(self.start()[0], 0)
        cases = {
            "Claude needs an API key": {"ANTHROPIC_APIKEY": "sk-ant-test-key"},
            "XIAOBRAIN_MI_TOKEN is not valid": {
                "ANTHROPIC_API_KEY": "sk-ant-test-key",
                "XIAOBRAIN_MI_TOKEN": "eyJkZXZpY2VJZCI6ICJhYmMiLCAidXNlcklkIjog",
            },
            "OpenAI needs an API key": {
                "ANTHROPIC_API_KEY": "sk-ant-test-key",
                "XIAOBRAIN_PROVIDER": "openai",
            },
        }
        for message, values in cases.items():
            with self.subTest(message):
                self.parameters(**values)
                code, calls, errors = self.start()
                self.assertEqual(code, 1)
                self.assertIn(message, errors)
                self.assertEqual(
                    calls[-2:], ["docker start xiaobrain", "old container started"]
                )
                self.assertNotIn("docker rm -f xiaobrain", calls)

    def test_an_answer_cut_off_on_its_way_is_not_taken_for_all_the_settings(self):
        self.assertEqual(self.start()[0], 0)
        (self.ctl / "ssm-cut-off").touch()  # the list arrives, the command fails
        code, calls, _ = self.start()
        self.assertEqual(code, 255)  # the exit code of the command that failed
        self.assertEqual(
            calls[-2:], ["docker start xiaobrain", "old container started"]
        )
        self.assertNotIn("docker rm -f xiaobrain", calls)

    def test_a_disk_that_does_not_mount_starts_nothing(self):
        # Not even the old container: it would run on the bare directory.
        self.assertEqual(self.start()[0], 0)
        (self.ctl / "mounted").unlink()
        (self.ctl / "mount-fails").touch()
        code, calls, errors = self.start()
        self.assertEqual((code, calls), (32, ["mount"]))

    def test_parameter_store_out_of_reach_keeps_the_old_container(self):
        self.assertEqual(self.start()[0], 0)
        (self.ctl / "ssm-down").touch()
        code, calls, errors = self.start()
        self.assertEqual(code, 1)
        self.assertEqual(
            calls,
            [
                "aws ssm get-parameters-by-path",
                "docker start xiaobrain",
                "old container started",
            ],
        )
        self.assertNotIn("Traceback", errors)

    def test_without_the_data_disk_nothing_is_started(self):
        # Starting the container without it would put a new, empty memory on
        # the system disk.
        (self.ctl / "disk").unlink()
        code, calls, errors = self.start()
        self.assertEqual((code, calls), (1, []))
        self.assertIn("data disk is not attached", errors)
        # It is attached a moment after the instance starts: three minutes
        # are waited for it.
        waits = (self.ctl / "sleeps").read_text().split()
        self.assertEqual(sum(int(w) for w in waits if w != "sleep"), 180)


AWS_STAND_IN = """#!/usr/bin/env bash
echo "aws $*" >> "$LOG"
case "$*" in
  *get-caller-identity*) echo 123456789012 ;;
  *"get-parameter --name /aws/service/"*) echo "ami-new-${8##*-}" ;;
  *"get-parameter --name /xiaobrain/"*) [ -n "$INSTALLED" ] || exit 255 ;;
  *StackStatus*) [ -n "$INSTALLED" ] && echo CREATE_COMPLETE || exit 255 ;;
  *"=='AmiId'"*) echo ami-old ;;
  *"=='InstanceType'"*) echo t4g.micro ;;
  *InstanceId*) echo i-1 ;;
  *describe-repositories*) [ -n "$INSTALLED" ] || exit 255 ;;
  *get-login-password*) echo registry-password ;;
esac
"""


class DeployScript(unittest.TestCase):
    """deploy/aws/deploy with stand-ins for aws, docker and the processor."""

    def deploy(self, answers, installed="", token=None, machine="x86_64"):
        with tempfile.TemporaryDirectory() as tmp:
            root, log = Path(tmp), Path(tmp) / "log"
            log.touch()
            commands = {
                "aws": AWS_STAND_IN,
                "docker": '#!/bin/sh\necho "docker $*" >> "$LOG"\n'
                'if [ "$1" = login ]; then cat >/dev/null; fi\n',
                "uname": f"#!/bin/sh\necho {machine}\n",
            }
            for name, text in commands.items():
                (root / name).write_text(text)
                (root / name).chmod(0o755)
            command = ["bash", str(ROOT / "deploy/aws/deploy")]
            if token is not None:
                (root / "mi.token").write_text(token)
                command.append(str(root / "mi.token"))
            done = subprocess.run(
                command,
                input=answers,
                capture_output=True,
                text=True,
                env={
                    "PATH": f"{tmp}:{os.environ['PATH']}",
                    "HOME": tmp,
                    "LOG": str(log),
                    "INSTALLED": installed,
                },
            )
            return done, log.read_text()

    TOKEN = '{"deviceId": "D", "userId": 1, "passToken": "P"}'

    def test_installing(self):
        done, log = self.deploy("y\nsk-ant-key\n\n", token=self.TOKEN)
        self.assertEqual(done.returncode, 0, done.stderr)
        encoded = base64.b64encode(self.TOKEN.encode()).decode()
        for part in (
            "--name /xiaobrain/ANTHROPIC_API_KEY --value sk-ant-key",
            "--name /xiaobrain/XIAOBRAIN_TIMEZONE --value Europe/London",
            f"--name /xiaobrain/XIAOBRAIN_MI_TOKEN --value {encoded}",
            "ecr create-repository",
            "docker build --platform linux/amd64",
            "InstanceType=t3.micro",
        ):
            self.assertIn(part, log)
        self.assertRegex(log, r"XIAOBRAIN_ADMIN_TOKEN --value [0-9a-f]{32}\n")
        self.assertNotIn("systemctl restart", log)
        self.assertNotIn("sk-ant-key", done.stdout + done.stderr)
        self.assertIn(
            "linux/arm64", self.deploy("y\nk\n\n", token=self.TOKEN, machine="arm64")[1]
        )

    def test_updating_keeps_the_server_and_its_settings(self):
        done, log = self.deploy("y\n", installed="1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("AmiId=ami-old InstanceType=t4g.micro", log)
        self.assertIn("docker build --platform linux/arm64", log)
        self.assertIn("systemctl restart xiaobrain", log)
        self.assertNotIn("put-parameter", log)

    def test_nothing_is_changed_without_a_yes_or_a_login(self):
        for answers, token, why in (
            ("n\n", self.TOKEN, "nothing was changed"),
            ("", self.TOKEN, ""),
            ("y\n", '{"micoapi": 1}', "is not a Xiaomi login"),
            ("y\n", None, "no Xiaomi login found"),
        ):
            with self.subTest(why):
                done, log = self.deploy(answers, token=token)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(why, done.stderr)
                self.assertNotRegex(log, "put-parameter|create|cloudformation deploy")


class OnServer(unittest.TestCase):
    """deploy/aws/on-server, with stand-ins for aws and for the server."""

    def run_it(self, *args, status="Success"):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            (Path(tmp) / "aws").write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "what = ' '.join(sys.argv)\n"
                "print(json.dumps(\n"
                "    {'Stacks': [{'Outputs': [{'OutputKey': 'InstanceId',"
                " 'OutputValue': 'i-1'}]}]} if 'describe-stacks' in what else\n"
                "    {'Command': {'CommandId': 'c-1'}} if 'send-command' in what else\n"
                f"    {{'Status': {status!r}, 'StandardOutputContent': 'out',"
                " 'StandardErrorContent': ''}))\n"
            )
            (Path(tmp) / "aws").chmod(0o755)
            notes = Path(tmp) / "妈妈 notes.md"
            notes.write_text("备用钥匙在花盆下面。", encoding="utf-8")
            done = subprocess.run(
                [sys.executable, str(ROOT / "deploy/aws/on-server")]
                + [str(notes) if a == "FILE" else a for a in args],
                capture_output=True,
                text=True,
                env={"PATH": tmp, "ON_SERVER_PAUSE": "0"},
            )
            calls = log.read_text().splitlines() if log.exists() else []
        return done, [json.loads(line) for line in calls]

    def sent(self, calls):
        call = next(c for c in calls if "send-command" in c)
        return json.loads(call[call.index("--parameters") + 1])["commands"][0]

    def test_a_document_arrives_whole(self):
        done, calls = self.run_it("doc", "add", "FILE")
        self.assertEqual((done.returncode, done.stdout), (0, "out"), done.stderr)
        # Run what the server would run, with a docker that stands for the
        # container.
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.write_text(
                '#!/bin/bash\n[ "$1" = ps ] && echo xiaobrain && exit\n'
                'if [ "$2" = -i ]; then cat; else printf "%s|" "$@"; fi\n'
            )
            docker.chmod(0o755)
            path = f"{tmp}:{os.environ['PATH']}"
            ran = subprocess.run(
                ["sh", "-c", self.sent(calls)],
                capture_output=True,
                text=True,
                env={"PATH": path},
            )
        self.assertIn("备用钥匙在花盆下面。", ran.stdout)
        self.assertIn("doc|add|/tmp/upload|--name|妈妈 notes.md|", ran.stdout)

    def test_diagnose_against_the_simulated_cloud(self):
        done, calls = self.run_it("diagnose")
        encoded = re.search(r"echo (\S{100,}) \| base64", self.sent(calls))[1]
        scope = {"__name__": "diagnose"}
        exec(base64.b64decode(encoded).decode(), scope)

        async def run():
            async with FakeMiCloud() as cloud:
                with tempfile.TemporaryDirectory() as tmp:
                    env = {
                        "XIAOBRAIN_DATA_DIR": tmp,
                        "MI_USER": cloud.username,
                        "MI_PASS": cloud.password,
                    }
                    with mock.patch.dict(os.environ, env):
                        speaker = XiaomiSpeaker(
                            Settings.load(), session=cloud.session()
                        )
                        await speaker.start()
                        cloud.hear("今天星期几", "星期六")
                        before = Path(tmp, "mi.token").read_text()
                        await scope["main"](cloud.session())
                        self.assertEqual(Path(tmp, "mi.token").read_text(), before)
                    return before

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            token = json.loads(asyncio.run(run()))
        self.assertIn("ok, 1 records, last '今天星期几'", out.getvalue())
        self.assertIn("playback status", out.getvalue())
        self.assertNotIn(token["passToken"], out.getvalue())

    def test_a_server_that_is_still_starting_says_so(self):
        _, calls = self.run_it("log")
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("docker", "journalctl", "tail"):
                (Path(tmp) / name).write_text(
                    "#!/bin/sh\n" + ("exit 1\n" if name == "docker" else "echo $0\n")
                )
                (Path(tmp) / name).chmod(0o755)
            ran = subprocess.run(
                ["sh", "-c", self.sent(calls)],
                capture_output=True,
                text=True,
                env={"PATH": f"{tmp}:{os.environ['PATH']}"},
            )
        self.assertEqual(ran.returncode, 1)
        self.assertIn("needs about five minutes", ran.stdout)
        self.assertIn("journalctl", ran.stdout)

    def test_other_commands(self):
        done, calls = self.run_it("quiet", "5")
        self.assertIn("/xiaobrain/XIAOBRAIN_IDLE_VOLUME", calls[0])
        self.assertIn("systemctl restart xiaobrain", self.sent(calls))
        _, calls = self.run_it("memory", "add", "a; rm -rf /")
        self.assertTrue(self.sent(calls).endswith("memory add 'a; rm -rf /'"))
        self.assertEqual(self.run_it("log", status="Failed")[0].returncode, 1)
        for wrong in ((), ("quiet",), ("doc", "add"), ("run",)):
            done, calls = self.run_it(*wrong)
            self.assertEqual((done.returncode, calls), (2, []), wrong)


class BuildContext(unittest.TestCase):
    """`fly deploy` and older Docker builders upload the whole directory, and
    the root Dockerfile copies all of it into the image."""

    def test_local_secrets_stay_out_of_every_build(self):
        ignored = {
            line.strip()
            for line in (ROOT / ".dockerignore").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        # Unlike in .gitignore, a pattern without **/ covers the top directory
        # only: `deploy/xiaobrain.env` and `deploy/xiaobrain-data/` are where
        # the Compose example puts the keys and the Xiaomi login.
        for pattern in (
            ".venv/",
            "**/xiaobrain-data/",
            "**/xiaobrain.yaml",
            "**/*.json",
            "**/*.env",
        ):
            self.assertIn(pattern, ignored)
        # Nothing an image is built from is caught by them.
        for needed in ("deploy/requirements.txt", "pyproject.toml", "pdm.lock"):
            self.assertTrue((ROOT / needed).is_file(), needed)
            self.assertFalse(needed.endswith((".json", ".env", ".yaml")), needed)


if __name__ == "__main__":
    unittest.main()
