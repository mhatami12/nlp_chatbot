import { ExternalLink } from 'lucide-react';

// Renders an answer's text. Plain text stays plain (white-space: pre-wrap keeps its
// line breaks); two kinds of links become clickable:
//  - lines "Source: <url>" (multi-part answers cite the pages of each item) become small
//    source chips, exactly like the ones under the whole answer ("Trier University", the
//    full URL on hover) instead of showing the long URL. Consecutive source lines form
//    one row; with more than one page the chips are numbered;
//  - the line "Contact details: <url>" that the backend adds under a not-covered answer
//    (src/services/default_contact.py) becomes the same chip, with "Contact details:" as
//    its label instead of the long URL;
//  - any other http(s) URL in the text becomes a link that is styled to be recognisable
//    at a glance (blue, underlined, with an "opens in a new tab" icon) - see .message-link.
const SOURCE_LINE = /^Source: (https?:\/\/\S+)$/;
const CONTACT_LINE = /^(Contact details): (https?:\/\/\S+)$/;
const URL_PATTERN = /(https?:\/\/[^\s)]+)/g;
// sentence punctuation right after a URL ("... see https://x.de/page.") is not part of it
const TRAILING_PUNCTUATION = /[.,;:!?'"]+$/;

function linkify(line, keyPrefix, openLinkLabel) {
  return line.split(URL_PATTERN).flatMap((part, i) => {
    if (!/^https?:\/\//.test(part)) return [part];
    const trailing = part.match(TRAILING_PUNCTUATION)?.[0] || '';
    const url = trailing ? part.slice(0, -trailing.length) : part;
    return [
      <a
        key={`${keyPrefix}-${i}`}
        className="message-link"
        href={url}
        target="_blank"
        rel="noopener noreferrer"
        title={`${url} (${openLinkLabel})`}
      >
        <span className="message-link-text">{url}</span>
        <ExternalLink size={13} className="message-link-icon" aria-hidden="true" />
      </a>,
      trailing,
    ];
  });
}

// one source chip: the university logo and the site name, the full URL on hover
function SourceChip({ url, label, openLinkLabel }) {
  return (
    <a
      className="source-chip"
      href={url}
      target="_blank"
      rel="noopener noreferrer"
      title={`${url} (${openLinkLabel})`}
    >
      <img src="/uni-trier-logo.jpg" alt="" className="source-chip-icon" />
      <span>{label}</span>
      <ExternalLink size={12} className="source-chip-arrow" aria-hidden="true" />
    </a>
  );
}

// [{ text }] for plain lines, [{ urls }] for a run of consecutive source lines,
// [{ contact: { label, url } }] for a contact line
function groupLines(lines) {
  const blocks = [];
  for (const line of lines) {
    const contact = line.match(CONTACT_LINE);
    if (contact) {
      blocks.push({ contact: { label: contact[1], url: contact[2] } });
      continue;
    }
    const source = line.match(SOURCE_LINE);
    const last = blocks[blocks.length - 1];
    if (source && last?.urls) last.urls.push(source[1]);
    else if (source) blocks.push({ urls: [source[1]] });
    else blocks.push({ text: line });
  }
  return blocks;
}

function MessageText({ text, siteName, openLinkLabel = 'opens in a new tab', verifyHint }) {
  const blocks = groupLines((text || '').split('\n'));
  return (
    <div className="message-text">
      {blocks.map((block, i) => {
        if (block.urls) {
          return (
            <span key={i} className="source-block">
              {verifyHint && <span className="source-hint">{verifyHint(block.urls.length)}</span>}
              <span className="source-chips source-chips-inline">
              {block.urls.map((url, j) => (
                <SourceChip
                  key={url}
                  url={url}
                  label={block.urls.length > 1 ? `${siteName} ${j + 1}` : siteName}
                  openLinkLabel={openLinkLabel}
                />
              ))}
              </span>
            </span>
          );
        }
        if (block.contact) {
          return (
            <span key={i} className="source-block">
              <span className="source-hint">{block.contact.label}:</span>
              <span className="source-chips source-chips-inline">
                <SourceChip url={block.contact.url} label={siteName} openLinkLabel={openLinkLabel} />
              </span>
            </span>
          );
        }
        return (
          <span key={i}>
            {linkify(block.text, i, openLinkLabel)}
            {i < blocks.length - 1 ? '\n' : ''}
          </span>
        );
      })}
    </div>
  );
}

export default MessageText;
