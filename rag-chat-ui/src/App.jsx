import { useState } from 'react';
import { Plus } from 'lucide-react';
import ChatMain from './components/ChatMain.jsx';
import ValidationNotice from './components/ValidationNotice.jsx';
import { strings } from './i18n/strings.js';

// One conversation per page: nothing is stored, a reload or "New chat" starts empty.
function App() {
  const t = strings;
  const [messages, setMessages] = useState([]);
  // bumped by "New chat", so ChatMain drops an answer still on its way for the old conversation
  const [conversationId, setConversationId] = useState(0);

  const handleNewChat = () => {
    setMessages([]);
    setConversationId((id) => id + 1);
  };

  return (
    <>
      {/* side panel: the university emblem and "New chat" (once there is a conversation) at the
          top, the permanent verify reminder at the bottom; on narrow screens a strip above the chat */}
      <aside className="side-panel">
        <div className="side-panel-top">
          {/* the emblem is an image; the name is text, so it stays sharp at every size */}
          <a className="uni-logo" href="https://www.uni-trier.de/" target="_blank" rel="noopener noreferrer">
            <img src="/uni-trier-emblem.png" alt="" />
            <span className="brand-text">
              <span className="brand-name">
                <span className="brand-uni">Universität</span> <span className="brand-trier">Trier</span>
              </span>
              <span className="brand-sub">{t.programmeName}</span>
            </span>
          </a>
          {messages.length > 0 && (
            <button type="button" className="new-chat-btn" onClick={handleNewChat} title={t.newChat}>
              <Plus size={16} aria-hidden="true" />
              <span>{t.newChat}</span>
            </button>
          )}
        </div>
        <ValidationNotice t={t} />
      </aside>
      <ChatMain
        t={t}
        messages={messages}
        setMessages={setMessages}
        conversationId={conversationId}
      />
    </>
  );
}

export default App;
