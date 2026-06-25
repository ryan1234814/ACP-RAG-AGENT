import { useState, useEffect, useRef } from 'react'
import axios from 'axios'
import { Search, Sparkles, BookOpen, Clock, Loader2, Send, Upload, FileText, CheckCircle2, AlertCircle } from 'lucide-react'
import './App.css'
import heroImg from './assets/hero.png'

const API_BASE = 'http://localhost:8000'

function App() {
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [papers, setPapers] = useState([])
  const fileInputRef = useRef(null)

  useEffect(() => {
    fetchPapers()
  }, [])

  const fetchPapers = async () => {
    try {
      const resp = await axios.get(`${API_BASE}/papers`)
      setPapers(resp.data.papers)
    } catch (err) {
      console.error('Failed to fetch papers:', err)
    }
  }

  const handleSearch = async (e) => {
    e.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const response = await axios.get(`${API_BASE}/ask_summarized`, {
        params: { q: query }
      })
      setResult(response.data)
    } catch (err) {
      console.error(err)
      const errorMsg = err.response?.data?.detail || 'Failed to fetch results. Please ensure the backend is running.'
      setError(errorMsg)
    } finally {
      setLoading(false)
    }
  }

  const handleFileUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    if (!file.name.endsWith('.pdf')) {
      setError('Only PDF files are supported.')
      return
    }

    const formData = new FormData()
    formData.append('file', file)

    setUploading(true)
    setError(null)
    try {
      await axios.post(`${API_BASE}/upload`, formData)
      await fetchPapers()
      // Reset file input
      if (fileInputRef.current) fileInputRef.current.value = ''
    } catch (err) {
      console.error(err)
      const errorMsg = err.response?.data?.detail || 'Failed to upload paper. Make sure it is a valid PDF.'
      setError(errorMsg)
    } finally {
      setUploading(false)
    }
  }

  return (
    <div className="container">
      <header className="fade-in">
        <img src={heroImg} alt="AI Assistant" className="hero-image" />
        <h1>Research Assistant</h1>
        <p style={{ color: '#94a3b8', fontSize: '1.2rem', maxWidth: '600px', margin: '0.5rem auto' }}>
          Query your academic papers with AI-powered RAG for deep analysis and concise takeaways.
        </p>
      </header>

      <main className="fade-in" style={{ animationDelay: '0.1s' }}>
        <div className="search-section">
          <form onSubmit={handleSearch} className="search-box">
            <Search size={24} color="#64748b" />
            <input
              type="text"
              placeholder="Ask a research question..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              disabled={loading || uploading}
            />
            <button type="submit" disabled={loading || uploading || !query.trim()}>
              {loading ? <Loader2 className="spinner" size={20} /> : <Send size={20} />}
              {loading ? 'Searching...' : 'Search'}
            </button>
          </form>

          <div className="upload-box">
            <input
              type="file"
              accept=".pdf"
              onChange={handleFileUpload}
              style={{ display: 'none' }}
              ref={fileInputRef}
            />
            <button 
              className="upload-btn" 
              onClick={() => fileInputRef.current.click()}
              disabled={uploading}
            >
              {uploading ? <Loader2 className="spinner" size={18} /> : <Upload size={18} />}
              {uploading ? 'Processing Paper...' : 'Upload PDF'}
            </button>
            <div className="papers-list">
              {papers.length > 0 ? (
                papers.slice(0, 3).map((p, i) => (
                  <span key={i} className="paper-tag">
                    <FileText size={12} /> {p.length > 20 ? p.substring(0, 17) + '...' : p}
                  </span>
                ))
              ) : (
                <span className="no-papers">No papers uploaded yet</span>
              )}
              {papers.length > 3 && <span className="paper-tag">+{papers.length - 3} more</span>}
            </div>
          </div>
        </div>

        {error && (
          <div className="error-message">
            <AlertCircle size={18} /> {error}
          </div>
        )}

        <div className="content-grid" style={{ marginTop: '2rem' }}>
          <section className="main-result">
            <h2><BookOpen size={20} /> Detailed Answer</h2>
            {loading ? (
              <div className="loading"><Loader2 className="spinner" size={48} /></div>
            ) : result ? (
              <div className="answer-text fade-in">
                {result.answer}
              </div>
            ) : (
              <div className="empty-state">
                {papers.length === 0 
                  ? "Upload a research paper to get started." 
                  : "Ask a question about your uploaded papers."}
              </div>
            )}
          </section>

          <aside className="summary-panel">
            <h2><Sparkles size={20} /> Key Takeaways</h2>
            {loading ? (
              <div className="loading"><Loader2 className="spinner" size={32} /></div>
            ) : result && result.summary ? (
              <div className="fade-in">
                {result.summary.split('\n').filter(s => s.trim()).map((point, i) => (
                  <div key={i} className="summary-item" style={{ animationDelay: `${i * 0.1 + 0.3}s` }}>
                    {point.replace(/^- /, '')}
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-state">
                Summary will appear here.
              </div>
            )}
          </aside>
        </div>
      </main>

      <footer style={{ textAlign: 'center', color: '#475569', marginTop: 'auto', padding: '2rem' }}>
        Powered by Gemini 1.5 Flash & FAISS
      </footer>
    </div>
  )
}

export default App
