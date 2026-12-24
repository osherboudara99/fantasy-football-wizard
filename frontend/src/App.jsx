import { useEffect, useRef, useState } from 'react'
import { fetchChat, fetchPlayers } from './api'
import ChatInput from './ChatInput'
import MessageBubble from './MessageBubble'
import ScoringSettings, { loadStoredScoringRules } from './ScoringSettings'
import SocialLinks from './SocialLinks'
import './App.css'

// Must match api/main.py's MAX_HISTORY_TURNS, MAX_QUESTION_LENGTH and
// MAX_ASSISTANT_TURN_LENGTH - the backend rejects a request (422) that
// exceeds any of them.
const MAX_HISTORY_TURNS = 20
const MAX_TURN_LENGTH = { user: 4000, assistant: 10000 }
const TRUNCATION_MARKER = ' […]'

// An answer can outgrow the history cap (the model may write up to 8192
// tokens), and it stays in state - so cap each echoed turn rather than let one
// long answer 422 every follow-up message.
function capTurn({ role, content }) {
  const limit = MAX_TURN_LENGTH[role]
  if (content.length <= limit) return { role, content }
  return { role, content: content.slice(0, limit - TRUNCATION_MARKER.length) + TRUNCATION_MARKER }
}

const SUGGESTED_QUESTIONS = [
  'Should I start Christian McCaffrey this week?',
  'Pick two to start from Malik Nabers, Mike Evans and DJ Moore',
  "Is now a good time to trade for Ja'Marr Chase?",
]

// The football from the favicon, drawn in chalk + pylon so it sits on the field.
function BallMark() {
  return (
    <svg className="ball-mark" viewBox="0 0 32 32" aria-hidden="true">
      <g transform="rotate(-28 16 16)">
        <ellipse cx="16" cy="16" rx="13" ry="7.5" fill="var(--pylon)" />
        <path d="M5 16h22" stroke="var(--pylon-ink)" strokeWidth="1.2" />
        <path
          d="M12.5 13v6M16 12.3v7.4M19.5 13v6"
          stroke="var(--chalk)"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
      </g>
    </svg>
  )
}

function App() {
  const [players, setPlayers] = useState([])
  const [playersError, setPlayersError] = useState(null)
  const [week, setWeek] = useState('')
  const [scoringRules, setScoringRules] = useState(loadStoredScoringRules())
  const [messages, setMessages] = useState([])
  const [submitting, setSubmitting] = useState(false)
  const scrollRef = useRef(null)

  useEffect(() => {
    fetchPlayers()
      .then(setPlayers)
      .catch((err) => setPlayersError(err.message))
  }, [])

  useEffect(() => {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    scrollRef.current?.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth' })
  }, [messages])

  async function handleSend(message, mentionedPlayers) {
    // Error bubbles are UI-only (not something the model said), and the backend
    // rejects more than MAX_HISTORY_TURNS turns, so send only the most recent
    // real exchanges.
    const history = messages
      .filter((m) => !m.error)
      .slice(-MAX_HISTORY_TURNS)
      .map(capTurn)
    // Trimming can cut mid-exchange; keep the conversation starting on a user turn.
    while (history.length && history[0].role !== 'user') history.shift()
    setMessages((prev) => [...prev, { role: 'user', content: message }])
    setSubmitting(true)
    try {
      const response = await fetchChat({
        message,
        mentionedPlayers,
        week: week ? Number(week) : null,
        history,
        scoringRules,
      })
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: response.answer,
          sources: response.sources,
          recommendation: response.recommendation,
          context: response.context,
        },
      ])
    } catch (err) {
      setMessages((prev) => [...prev, { role: 'assistant', content: err.message, error: true }])
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="app">
      <header className="scorebug">
        <h1 className="wordmark">
          <BallMark />
          Fantasy Football Wizard
        </h1>
        <div className="scorebug-controls">
          <ScoringSettings onRulesChange={setScoringRules} />
          <label className="week-field" title="Leave empty for the upcoming week">
            Week
            <input
              type="number"
              min="1"
              max="22"
              placeholder="Next"
              value={week}
              onChange={(e) => setWeek(e.target.value)}
            />
          </label>
        </div>
      </header>

      {playersError && (
        <p className="error">Player search is unavailable: {playersError}. You can still type names.</p>
      )}

      <main className="message-list">
        {messages.length === 0 && (
          <section className="kickoff">
            <h2>Who should you start this week?</h2>
            <p>
              Ask about a start/sit call, a trade, or one player. Answers use this week&apos;s
              stats, injury reports, and news, with the sources listed.
            </p>
            <div className="play-calls">
              {SUGGESTED_QUESTIONS.map((question) => (
                <button
                  key={question}
                  type="button"
                  onClick={() => handleSend(question, [])}
                  disabled={submitting}
                >
                  {question}
                </button>
              ))}
            </div>
          </section>
        )}
        {messages.map((message, i) => (
          <MessageBubble key={i} {...message} />
        ))}
        {submitting && (
          <p className="huddle" role="status">
            Reading stats and news…
          </p>
        )}
        <div ref={scrollRef} />
      </main>

      <ChatInput players={players} onSend={handleSend} disabled={submitting} />

      <footer className="app-footer">
        <span>Osher Boudara</span>
        <SocialLinks />
      </footer>
    </div>
  )
}

export default App
