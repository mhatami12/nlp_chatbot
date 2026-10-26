// Renders an answer's text. Plain text stays plain (white-space: pre-wrap keeps its
// line breaks); two kinds of links become clickable:
//  - lines "Source: <url>" (multi-part answers cite the pages of each item) become small
//    source chips, exactly like the ones under the whole answer ("Trier University", the
//    full URL on hover) instead of showing the long URL. Consecutive source lines form
//    one row; with more than one page the chips are numbered;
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

// [{ text }] for plain lines, [{ urls }] for a run of consecutive source lines
function groupLines(lines) {
  const blocks = [];
  for (const line of lines) {
    const source = line.match(SOURCE_LINE);
    const last = blocks[blocks.length - 1];
    if (source && last?.urls) last.urls.push(source[1]);
    else if (source) blocks.push({ urls: [source[1]] });
    else blocks.push({ text: line });
  }
  return blocks;
}

function MessageText({ text, siteName }) {
  const blocks = groupLines((text || '').split('\n'));
  return (
    <div className="message-text">
      {blocks.map((block, i) => {
        if (block.urls) {
          return (
            <span key={i} className="source-chips source-chips-inline">
              {block.urls.map((url, j) => (
                <a
                  key={url}
                  className="source-chip"
                  href={url}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={url}
                >
                  <img src="/uni-trier-logo.jpg" alt="" className="source-chip-icon" />
                  <span>{block.urls.length > 1 ? `${siteName} ${j + 1}` : siteName}</span>
                </a>
              ))}
            </span>
          );
        }
        return (
          <span key={i}>
            {linkify(block.text, i)}
            {i < blocks.length - 1 ? '\n' : ''}
          </span>
        );
      })}
    </div>
  );
}

export default MessageText;
