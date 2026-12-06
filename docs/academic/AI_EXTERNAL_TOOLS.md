# Use of AI and External Tools — working inventory

Mandatory appendix of official template: list exact tool/model names and versions and the purpose. Each member must confirm their own tool usage; do not infer model identities from nicknames or fabricate exact versions. All team members are responsible for understanding the complete implementation and report.

| Tool / model | Verified usage | Version status |
|---|---|---|
| ChatGPT GPT-6.2 | Experimental planning, implementation, debugging, numerical verification, consolidation assistance | Model family identified in current chat |
| Claude Opus (independent review) | Duplicate audit, equivalence and statistical tests, error analysis, reproducibility, academic design | Exact model version not verified; confirm from agent logs |
| OpenAI Codex CLI | Research code review / implementation attempts | Exact CLI/model version to confirm; requested sol-6.2 was rejected during Wave5, not claim successful use of that model |
| Other coding assistants / team tools | Collect each member's record | Confirm |
| uv, PyTorch, timm, sklearn, DINOv2 | Environment management, training and numerical research | Measured versions and pretrained provenance in docs/reproducibility/ENVIRONMENTS.md |

General-purpose pretrained models are allowed under the verified competition rules; external datasets and astronomy-specific pretrained models are prohibited. Do not conceal AI assistance. State any additional tools actually used, exact version and purpose.

Current installed CLI versions (observed during consolidation, not proof of versions used earlier):

- Codex CLI: codex-cli 0.172.0
- Claude Code: 2.1.332 (Claude Code)
