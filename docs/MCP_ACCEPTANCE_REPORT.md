# Challenge 8 — Independent MCP Client Acceptance Report

Verified against `challenges/ch08_mcp/meridian_ops_server.py` using the official **Model Context Protocol Inspector CLI** (`@modelcontextprotocol/inspector --cli`) — completely independent of Meridian's custom `MCPAgentToolManager` — plus unauthenticated HTTP probe checks.

## Off-the-Shelf Desktop / IDE Client Configuration
Ready-to-import config is provided in [claude_desktop_config.json](file:///home/sp/ai-hackathon-2026/challenges/ch08_mcp/claude_desktop_config.json) for Claude Desktop, Cursor, or VS Code MCP clients (`meridian-ops-stdio` for local `stdio` and `meridian-ops-http` for Bearer-authenticated Streamable HTTP). *(Note: GUI desktop screenshot requires running the local desktop app interactively; CLI protocol acceptance below was executed verbatim against `@modelcontextprotocol/inspector --cli`.)*

---

## 1. Official MCP Inspector CLI over `stdio`
**Command:**
```bash
npx --yes @modelcontextprotocol/inspector --cli \
  /home/sp/ai-hackathon-2026/venv/bin/python -m challenges.ch08_mcp.meridian_ops_server --transport stdio \
  --method tools/list
```
- **Observed exit code:** `0`
- **Verified capabilities:** Discovered tools (`get_order` with `readOnlyHint: true`, `search_orders`, etc.), resource `meridian://policies` (`policy-index`), and prompt `delay-apology` (`--method resources/list`, `--method prompts/list`, both `rc=0`).
- **Observed `--method tools/call --tool-name get_order --tool-arg order_id=ORD-2026-1008` (`rc=0`):**
```json
{
  "content": [
    {
      "type": "text",
      "text": "{\n  \"order_id\": \"ORD-2026-1008\",\n  \"customer\": \"Apex Industrial Corp\",\n  \"customer_contact\": \"John Miller\",\n  \"customer_email\": \"purchasing@apexind.com\",\n  \"status\": \"Awaiting Shipment\",\n  \"order_date\": \"2026-01-14\",\n  \"required_date\": \"2026-01-23\",\n  \"shipping_carrier\": \"FedEx Freight\",\n  \"total_amount\": 5957.69"
    }
  ]
}
```

---

## 2. Unauthenticated Streamable HTTP Request Rejected (`401`)
**Target:** `python -m challenges.ch08_mcp.desk serve --transport http --host 127.0.0.1 --port <port>`
- **Observed HTTP response (no `Authorization` header):**
```text
status=401 body={"error": "invalid_token", "error_description": "Authentication required"}
```

---

## 3. Read-Scoped Token Permitted on Reads, Denied on Write Tools
**Read tool with `Authorization: Bearer meridian-read-token` (`rc=0`):**
```bash
npx --yes @modelcontextprotocol/inspector --cli http://127.0.0.1:<port>/mcp --transport http \
  --header "Authorization: Bearer meridian-read-token" \
  --method tools/call --tool-name get_order --tool-arg order_id=ORD-2026-1008
```
- Returned `ORD-2026-1008` (`Apex Industrial Corp`, `total_amount: 5957.69`).

**Write tool (`draft_email`) with `Authorization: Bearer meridian-read-token` (`rc=5`, denied):**
```json
{
  "content": [
    {
      "type": "text",
      "text": "Error executing tool draft_email: Forbidden: tool 'draft_email' requires 'write' scope (token scopes=['read'])."
    }
  ],
  "isError": true
}
```
```json
{"error":{"code":"tool_is_error","message":"Tool 'draft_email' returned isError:true."}}
```

---

## 4. Write-Scoped Token Permitted on `draft_email`
**Same tool call with `Authorization: Bearer meridian-write-token` (`rc=0`):**
```json
{
  "structuredContent": {
    "result": {
      "ok": true,
      "sent": false,
      "to": "purchasing@apexind.com",
      "subject": "InspectorWriteTest",
      "note": "Draft email saved to outbox/ only. No email was transmitted."
    }
  },
  "isError": false
}
```
