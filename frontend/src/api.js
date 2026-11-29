// Thin client over the FastAPI backend (../../api/main.py). No orchestration or
// business logic here - just request/response shaping for the endpoints the UI
// needs.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

// FastAPI returns `detail` as a string for HTTPException, but as an array of
// {loc, msg, type, ...} objects for 422 validation errors - passing that array
// straight to `new Error()` is what renders as "[object Object]".
function formatDetail(detail) {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((err) => {
        const loc = Array.isArray(err?.loc) ? err.loc.filter((part) => part !== 'body').join('.') : ''
        return loc ? `${loc}: ${err?.msg ?? 'invalid'}` : (err?.msg ?? JSON.stringify(err))
      })
      .join('; ')
  }
  return detail ? JSON.stringify(detail) : null
}

async function parseErrorDetail(response) {
  let body = null
  try {
    body = await response.json()
  } catch {
    // Non-JSON error body (e.g. a proxy error page) - fall back to statusText.
  }
  console.error(`[api] ${response.status} ${response.url}`, body)
  return formatDetail(body?.detail) || response.statusText || `Request failed (${response.status})`
}

export async function fetchPlayers() {
  const response = await fetch(`${API_BASE_URL}/players`)
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response))
  }
  return response.json()
}

export async function fetchScoringRules({ base, baseHint, customDescription }) {
  const response = await fetch(`${API_BASE_URL}/scoring-rules`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      base,
      base_hint: baseHint ?? 'ppr',
      custom_description: customDescription ?? null,
    }),
  })
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response))
  }
  return response.json()
}

export async function fetchChat({ message, mentionedPlayers, week, history, scoringRules }) {
  console.debug('[api] POST /chat', {
    messageLength: message.length,
    mentionedPlayers,
    week,
    historyTurns: (history ?? []).map(({ role, content }) => [role, content.length]),
    customScoring: scoringRules != null,
  })
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      mentioned_players: mentionedPlayers ?? [],
      week: week ?? null,
      history: history ?? [],
      scoring_rules: scoringRules ?? null,
    }),
  })
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response))
  }
  return response.json()
}
