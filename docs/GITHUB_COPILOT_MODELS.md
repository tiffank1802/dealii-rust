# Optional GitHub Copilot models for Carter

The existing Carter agent assignments remain unchanged. Two opt-in Carter
Engineer agents are available in the workspace OpenCode configuration:

| Agent | OpenCode model ID |
| --- | --- |
| `carter-engineer-copilot-sonnet` | `github-copilot/claude-sonnet-5-5` |
| `carter-engineer-copilot-codex` | `github-copilot/gpt-5.3-codex` |

To use one, connect OpenCode to GitHub Copilot with `/connect`, choose GitHub
Copilot, and complete its device sign-in. Then select the Copilot-backed Carter
Engineer agent for the task. Model availability depends on the signed-in
Copilot account and any organization policy; if an agent's model is unavailable,
use the existing `carter-engineer-local` agent instead.

These are separate, explicitly named agents rather than replacements or
automatic fallbacks. No Copilot credentials or tokens belong in repository
configuration. The integration uses OpenCode's built-in GitHub Copilot provider
and model catalog; consult the [OpenCode provider guide](https://opencode.ai/docs/providers/)
and [GitHub's supported Copilot models](https://docs.github.com/en/copilot/reference/ai-models/supported-models)
for current connection and availability details.
