// Renders an answer's text. Plain text stays plain (white-space: pre-wrap keeps its
// line breaks); two kinds of links become clickable:
//  - a line "Source: <url>" (multi-part answers cite one source per item) becomes a
//    small source chip, exactly like the one under the whole answer ("Trier University",
//    the full URL on hover) instead of showing the long URL;
//  - any other http(s) URL in the text becomes a normal link that wraps.
const SOURCE_LINE = /^Source: (https?:\/\/\S+)$/;
const URL_PATTERN = /(https?:\/\/[^\s)]+)/g;

function linkify(line, keyPrefix) {
  return line.split(URL_PATTERN).map((part, i) =>
    /^https?:\/\//.test(part) ? (
      <a key={`${keyPrefix}-${i}`} className="message-link" href={part} target="_blank" rel="noopener noreferrer">
        {part}
      </a>
    ) : (
      part
    ),
  );
}

function MessageText({ text, siteName }) {
  const lines = (text || '').split('\n');
  return (
    <div className="message-text">
      {lines.map((line, i) => {
        const source = line.match(SOURCE_LINE);
        const content = source ? (
          <a
            className="source-chip source-chip-inline"
            href={source[1]}
            target="_blank"
            rel="noopener noreferrer"
            title={source[1]}
          >
            <img src="/uni-trier-logo.jpg" alt="" className="source-chip-icon" />
            <span>{siteName}</span>
          </a>
        ) : (
          linkify(line, i)
        );
        return (
          <span key={i}>
            {content}
            {i < lines.length - 1 && !source ? '\n' : ''}
          </span>
        );
      })}
    </div>
  );
}

export default MessageText;
