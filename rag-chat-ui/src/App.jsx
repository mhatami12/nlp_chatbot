import { useState } from 'react';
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
      <ValidationNotice t={t} />
      <ChatMain
        t={t}
        messages={messages}
        setMessages={setMessages}
        conversationId={conversationId}
        onNewChat={handleNewChat}
      />
    </>
  );
}

export default App;
