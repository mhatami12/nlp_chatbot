import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import ConsentGate from './components/ConsentGate.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <ConsentGate>
      <App />
    </ConsentGate>
  </StrictMode>,
)
