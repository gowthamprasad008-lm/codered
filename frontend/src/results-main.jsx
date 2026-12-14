import React from 'react'
import ReactDOM from 'react-dom/client'
import ResultsPage from './ResultsPage.jsx'
import resultsSummary from '../../backend/data/results_summary.json'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <ResultsPage initialSummary={resultsSummary} />
  </React.StrictMode>,
)
