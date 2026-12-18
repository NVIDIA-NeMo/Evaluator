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

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_formal_review_rubric_is_inert_and_uses_formal_submission() -> None:
    """Keep policy loading separate from invocation and GitHub publication."""
    rubric = (ROOT / ".github/review-policy/SKILL.md").read_text()
    metadata = yaml.safe_load(rubric.split("---", 2)[1])
    assert metadata["name"] == "pr-review"
    assert metadata["disable-model-invocation"] is True
    assert metadata["user_invocable"] is False
    assert "mode=light" in rubric
    assert "mode=strict" in rubric
    assert "Do not run GitHub commands or" in rubric
    assert "Never approve an incomplete" in rubric


def test_review_policy_preserves_the_retired_light_review_rules() -> None:
    """Preserve the legacy review focus and exclusions in the formal rubric."""
    rubric = (ROOT / ".github/review-policy/SKILL.md").read_text()
    for rule in (
        "Critical bugs or logic errors",
        "Typos in code, comments, or strings",
        "Missing or insufficient test coverage for changed code",
        "Outdated or inaccurate documentation affected by the changes",
        "Style preferences or formatting",
        "Minor naming suggestions",
        "Architectural opinions or refactoring ideas",
        "Performance unless there is a clear, measurable issue",
    ):
        assert rule in rubric
    assert "post comments directly" in rubric
    assert 'post "LGTM"' not in rubric
