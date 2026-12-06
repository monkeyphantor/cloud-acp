<p align="center">
  <img src="assets/cloud-acp.svg" alt="Cloud ACP icon" width="128" height="128">
</p>

# Cloud ACP

Two local [Agent Client Protocol (ACP)](https://agentclientprotocol.com/) servers that connect an ACP-compatible editor to **Azure OpenAI / Foundry** or **Amazon Bedrock**. Both use the shared `acp_core.py` runtime for ACP communication, session history, and workspace tools.

## Requirements

- Python 3.10 or later
- An ACP client. [Zed](https://zed.dev/docs/ai/external-agents) supports custom external agents directly; see the [ACP client directory](https://agentclientprotocol.com/get-started/clients) for other editors and applications, including JetBrains IDEs, Neovim, and VS Code extensions. Configuration support differs by client.
- For Azure: [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) and access to Azure OpenAI / Foundry.
- For Bedrock: AWS credentials (for example, an AWS profile or IAM Identity Center SSO) and permission to use Amazon Bedrock in the selected region.

## Install

Clone this private repository, then create an isolated Python environment and install the provider SDKs:

```sh
git clone https://github.com/monkeyphantor/cloud-acp.git
cd cloud-acp
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install openai azure-identity boto3
```

`azure-core` and `botocore` are installed as dependencies of these SDKs. Keep `.venv` in this directory; it is ignored by Git.

## Set up provider access

### Azure OpenAI / Foundry

Sign in using Azure CLI before starting the Azure server:

```sh
az login
```

The server discovers accessible Azure accounts and deployments using your Azure CLI identity. To use a fixed endpoint instead, set `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_DEPLOYMENTS` in the agent's `env` configuration below. `AZURE_OPENAI_API_KEY` is optional; without it, the server uses Microsoft Entra ID. `AZURE_TENANT_ID` can select a tenant.

The Azure server also offers resource and deployment management commands such as `/provision`, `/deploy`, and `/undeploy`. These can create billable Azure resources or delete deployments; confirm the target subscription and expected costs before using them.

### Amazon Bedrock

Configure AWS credentials using your preferred AWS credential method. For an IAM Identity Center profile, for example:

```sh
aws configure sso
aws sso login --profile YOUR_PROFILE
```

The default region is `eu-central-1`. Set `AWS_REGION` (or `AWS_DEFAULT_REGION`) and, if needed, `AWS_PROFILE` in the agent configuration. The server discovers available models and inference profiles; model access must be enabled for your AWS account and region. Bedrock requests can incur charges.

## Configure Zed

In Zed, open **Agent Settings → External Agents → Add Agent → Add Custom Agent**. Add these entries to `~/.config/zed/settings.json` (macOS and Linux), or merge them into the existing `agent_servers` object. Replace `/absolute/path/to/cloud-acp` with the actual clone location. Use absolute paths; Zed launches the process directly, without shell expansion.

```json
{
  "agent_servers": {
    "Azure ACP": {
      "type": "custom",
      "command": "/absolute/path/to/cloud-acp/.venv/bin/python",
      "args": ["/absolute/path/to/cloud-acp/azure_acp.py"],
      "env": {}
    },
    "Bedrock ACP": {
      "type": "custom",
      "command": "/absolute/path/to/cloud-acp/.venv/bin/python",
      "args": ["/absolute/path/to/cloud-acp/bedrock_acp.py"],
      "env": {
        "AWS_REGION": "eu-central-1"
      }
    }
  }
}
```

Optional values, such as `AWS_PROFILE`, `AZURE_TENANT_ID`, or `AZURE_OPENAI_ENDPOINT`, can be added to the relevant `env` object. Avoid putting credentials in this repository or sharing settings files that contain secrets. Start a new thread from Zed's Agent Panel and select **Azure ACP** or **Bedrock ACP**.

Both servers communicate over ACP on standard input/output; do not launch them in a terminal and redirect their output. For another ACP client, register the same Python executable and script arguments using that client's custom-agent configuration.

## Available commands

- **Azure ACP:** `/models`, `/deploy`, `/undeploy`, `/provision`, `/tenant`, `/refresh`, and `/logout`.
- **Bedrock ACP:** `/model-list` (optionally `/model-list --probe`), `/refresh`, and `/credits`.
- **Both:** shared session, workspace, and tool functionality from `acp_core.py`.

## Files and local data

The three Python files must stay together because each provider imports `acp_core.py`. Runtime caches and session history are stored under the user's Zed configuration directory, not in this repository. The `.gitignore` allowlist keeps the repository focused on the server code, this README, and its icon.
