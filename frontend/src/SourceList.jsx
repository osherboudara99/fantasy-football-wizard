export default function SourceList({ sources }) {
  if (!sources || sources.length === 0) return null

  return (
    <details className="source-list">
      <summary>{sources.length === 1 ? '1 news source' : `${sources.length} news sources`}</summary>
      <ul>
        {sources.map((item) => (
          <li key={item.link}>
            <a href={item.link} target="_blank" rel="noreferrer">
              {item.title}
            </a>
            {(item.source || item.published_at) && (
              <span className="source-meta">
                {[
                  item.source,
                  item.published_at &&
                    new Date(item.published_at).toLocaleDateString(undefined, {
                      month: 'short',
                      day: 'numeric',
                    }),
                ]
                  .filter(Boolean)
                  .join(', ')}
              </span>
            )}
          </li>
        ))}
      </ul>
    </details>
  )
}
