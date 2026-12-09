# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pin CI workflow token scopes and run the hardened workflow scripts offline."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
SPDX_HEADER = "# SPDX-License-Identifier: Apache-2.0\n"
READ_ONLY_TEST_JOBS = [
    ("cicd-main.yml", "linting"),
    ("cicd-main.yml", "cicd-unit-tests-nemo-evaluator"),
    ("cicd-main.yml", "cicd-network-tests-nemo-evaluator"),
    ("cicd-main.yml", "Coverage"),
    ("install-test.yml", "test-nemo-evaluator"),
    ("install-test.yml", "check-imports"),
    ("oss-pr-checks.yml", "lint"),
    ("oss-pr-checks.yml", "install-test"),
    ("oss-pr-checks.yml", "test"),
    ("oss-pr-checks.yml", "copyright"),
]
RESULT_SUMMARY_JOBS = [
    ("cicd-main.yml", "Nemo_CICD_Test"),
    ("install-test.yml", "install-test-summary"),
    ("copyright-check.yml", "copyright-check-summary"),
]
LABEL_HARNESS = """
const fs = require("fs");
const created = [];
const github = { rest: { issues: {
  getLabel: async () => { const error = new Error("Not Found"); error.status = 404; throw error; },
  createLabel: async (params) => { created.push(params); },
} } };
const context = { repo: { owner: "NVIDIA-NeMo", repo: "Evaluator" } };
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
new AsyncFunction("require", "github", "context", fs.readFileSync(process.argv[2], "utf8"))(require, github, context)
  .then(() => fs.writeFileSync(process.argv[3], JSON.stringify(created)));
"""


def load_workflow(name: str) -> dict:
    """Parse one workflow file.

    Args:
        name: File name under ``.github/workflows``.

    Returns:
        The parsed workflow document.
    """
    return yaml.safe_load((WORKFLOWS / name).read_text())


def render(template: str, context: dict[str, str]) -> str:
    """Substitute expressions into text the way the runner does before a step starts.

    Args:
        template: Step text that may contain ``${{ ... }}`` expressions.
        context: Value for each expression the text is allowed to use.

    Returns:
        The text with every expression replaced by its context value.
    """
    return EXPRESSION.sub(lambda match: context[match.group(1)], template)


def step_env(step: dict, context: dict[str, str]) -> dict[str, str]:
    """Build the process environment the runner gives a step.

    Args:
        step: Parsed workflow step.
        context: Value for each expression the step env is allowed to use.

    Returns:
        The current environment plus the step's rendered ``env`` block.
    """
    rendered = {key: render(str(value), context) for key, value in step.get("env", {}).items()}
    return {**os.environ, **rendered}


def spdx_step() -> dict:
    """Return the SPDX header check step from the OSS PR workflow.

    Returns:
        The step that checks the changed Python files.
    """
    steps = load_workflow("oss-pr-checks.yml")["jobs"]["copyright"]["steps"]
    return next(step for step in steps if step.get("if") == "steps.changed.outputs.files != ''")


def run_spdx_check(files: str, workdir: Path) -> subprocess.CompletedProcess:
    """Run the real SPDX check step with the given changed-file output.

    Args:
        files: Value of ``steps.changed.outputs.files``.
        workdir: Checkout directory that holds the changed files.

    Returns:
        The completed bash process.
    """
    step = spdx_step()
    context = {"steps.changed.outputs.files": files}
    script = workdir.parent / "spdx-step.sh"
    script.write_text(render(step["run"], context))
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", str(script)],
        cwd=workdir,
        env=step_env(step, context),
        capture_output=True,
        text=True,
        check=False,
    )


def run_label_step(release_branch: str, workdir: Path) -> list[dict]:
    """Run the changelog label script with a stub GitHub client.

    Args:
        release_branch: Value of ``inputs.release-branch``.
        workdir: Directory the script runs in.

    Returns:
        The parameters of every label the script created.
    """
    steps = load_workflow("changelog-build.yml")["jobs"]["changelog"]["steps"]
    step = next(step for step in steps if step.get("name") == "Create or update label")
    context = {"inputs.release-branch": release_branch}
    harness = workdir / "harness.js"
    script = workdir / "label.js"
    result = workdir / "created.json"
    harness.write_text(LABEL_HARNESS)
    script.write_text(render(step["with"]["script"], context))
    subprocess.run(
        ["node", str(harness), str(script), str(result)],
        cwd=workdir,
        env=step_env(step, context),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.read_text())


@pytest.mark.parametrize(("workflow", "job_name"), READ_ONLY_TEST_JOBS)
def test_test_jobs_read_contents_without_persisted_credentials(workflow: str, job_name: str) -> None:
    """Test jobs get Contents read and keep no checkout token."""
    document = load_workflow(workflow)
    job = document["jobs"][job_name]
    assert job.get("permissions", document.get("permissions")) == {"contents": "read"}
    checkouts = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]
    assert checkouts
    assert all(step["with"]["persist-credentials"] is False for step in checkouts)


@pytest.mark.parametrize(("workflow", "job_name"), RESULT_SUMMARY_JOBS)
def test_result_summaries_only_read_their_run(workflow: str, job_name: str) -> None:
    """Result summaries read Actions data and hold no write scope."""
    permissions = load_workflow(workflow)["jobs"][job_name]["permissions"]
    assert permissions["actions"] == "read"
    assert set(permissions.values()) == {"read"}


def test_cicd_main_requests_an_oidc_token_only_for_pre_flight() -> None:
    """Only pre-flight gets an OIDC token, which it sends to the CI-Events token broker for the SSO check."""
    document = load_workflow("cicd-main.yml")
    assert document["permissions"] == {"contents": "read"}
    assert document["jobs"]["pre-flight"]["permissions"] == {"contents": "read", "id-token": "write"}
    other_jobs = [job for name, job in document["jobs"].items() if name != "pre-flight"]
    assert all("id-token" not in job.get("permissions", {}) for job in other_jobs)


def test_coverage_fake_posts_the_same_statuses_with_the_job_token() -> None:
    """Coverage_Fake posts both codecov statuses on the run's commit with Statuses write only."""
    job = load_workflow("cicd-main.yml")["jobs"]["Coverage_Fake"]
    assert job["permissions"] == {"statuses": "write"}
    assert job["environment"] == "nemo-ci"
    assert "secrets." not in yaml.safe_dump(job)
    (step,) = job["steps"]
    assert step["with"]["github-token"] == "${{ github.token }}"
    script = step["with"]["script"]
    assert "const sha = context.sha;" in script
    assert script.count("state: 'success'") == 2
    assert "context: 'codecov/patch'" in script
    assert "context: 'codecov/project'" in script


def test_shared_import_check_is_pinned_to_a_commit() -> None:
    """The FW-CI-templates checkout used for the import check names a full commit SHA."""
    steps = load_workflow("install-test.yml")["jobs"]["check-imports"]["steps"]
    (shared,) = [step for step in steps if step.get("with", {}).get("repository") == "NVIDIA-NeMo/FW-CI-templates"]
    assert re.fullmatch(r"[0-9a-f]{40}", shared["with"]["ref"])


def test_spdx_check_passes_real_changed_files(tmp_path: Path) -> None:
    """Changed files from recent runs with headers pass exactly as before."""
    workdir = tmp_path / "checkout"
    files = ["src/nemo_evaluator/environments/harbor.py", "tests/test_environments/test_harbor_image_build_requests.py"]
    for name in files:
        (workdir / name).parent.mkdir(parents=True, exist_ok=True)
        (workdir / name).write_text(SPDX_HEADER)
    result = run_spdx_check(" ".join(files) + " ", workdir)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "All changed Python files carry SPDX headers.\n"


def test_spdx_check_lists_files_without_header(tmp_path: Path) -> None:
    """A changed file without a header fails the check and is listed."""
    workdir = tmp_path / "checkout"
    workdir.mkdir()
    (workdir / "good.py").write_text(SPDX_HEADER)
    (workdir / "bad.py").write_text("print('no header')\n")
    result = run_spdx_check("good.py bad.py missing.py ", workdir)
    assert result.returncode == 1
    assert result.stdout == "::error::Files missing SPDX-License-Identifier header:\n  bad.py\n"


def test_spdx_check_keeps_hostile_file_names_literal(tmp_path: Path) -> None:
    """Shell syntax in changed file names is never executed."""
    workdir = tmp_path / "checkout"
    workdir.mkdir()
    result = run_spdx_check("$(touch subst-sentinel)a.py `touch tick-sentinel`.py ", workdir)
    assert result.returncode == 0, result.stderr
    assert not (workdir / "subst-sentinel").exists()
    assert not (workdir / "tick-sentinel").exists()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to run the github-script body")
def test_changelog_label_uses_the_release_branch(tmp_path: Path) -> None:
    """A normal release branch creates the same label as before."""
    created = run_label_step("r0.3.0", tmp_path)
    assert created == [
        {
            "owner": "NVIDIA-NeMo",
            "repo": "Evaluator",
            "name": "r0.3.0",
            "color": "0366d6",
            "description": "Release r0.3.0",
        }
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to run the github-script body")
def test_changelog_label_keeps_hostile_release_branch_literal(tmp_path: Path) -> None:
    """Script syntax in the release branch input becomes part of the label name only."""
    branch = "r1.0'; require('fs').writeFileSync('label-sentinel', ''); '"
    created = run_label_step(branch, tmp_path)
    assert [label["name"] for label in created] == [branch]
    assert not (tmp_path / "label-sentinel").exists()
