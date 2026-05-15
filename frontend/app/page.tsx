'use client';

import { useState, useEffect } from 'react';
import styles from './page.module.css';

interface TreeInfo {
  total_pages: number;
  chapters_count: number;
  sections_count: number;
}

interface UsageInfo {
  total_tokens: number;
  cost_usd: number;
  calls: Array<{
    label: string;
    model: string;
    prompt: number;
    completion: number;
    total: number;
    cost_usd: number;
  }>;
}

interface QueryResponse {
  answer: string;
  usage: UsageInfo;
}

export default function Home() {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [answer, setAnswer] = useState('');
  const [usage, setUsage] = useState<UsageInfo | null>(null);
  const [treeInfo, setTreeInfo] = useState<TreeInfo | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchTreeInfo();
  }, []);

  const fetchTreeInfo = async () => {
    try {
      const res = await fetch('http://localhost:8000/tree-info');
      if (res.ok) {
        const data = await res.json();
        setTreeInfo(data);
      }
    } catch (err) {
      console.error('Failed to fetch tree info', err);
    }
  };

  const handleQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setError('');
    setAnswer('');
    setUsage(null);

    try {
      const res = await fetch('http://localhost:8000/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });

      if (res.ok) {
        const data: QueryResponse = await res.json();
        setAnswer(data.answer);
        setUsage(data.usage);
      } else {
        const errData = await res.json();
        setError(errData.detail || 'Something went wrong');
      }
    } catch (err) {
      setError('Failed to connect to backend. Make sure the API is running and the OPENAI_API_KEY is set.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className={styles.main}>
      <div className={styles.container}>
        <header className={styles.header}>
          <div className={styles.badge}>Vectorless RAG</div>
          <h1>UDCPR AI Assistant</h1>
          <p className={styles.subtitle}>
            Intelligent Q&A powered by hierarchical tree-based retrieval
          </p>
        </header>

        <section className={styles.searchSection}>
          <form onSubmit={handleQuery} className={styles.searchForm}>
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask about FSI, setbacks, parking requirements..."
              className={styles.searchInput}
              disabled={loading}
            />
            <button type="submit" className={styles.searchButton} disabled={loading}>
              {loading ? <span className={styles.spinner}></span> : 'Query'}
            </button>
          </form>
        </section>

        {error && (
          <div className={`${styles.errorCard} animate-fade-in`}>
            <p>{error}</p>
          </div>
        )}

        {(answer || usage) && (
          <section className={`${styles.resultSection} animate-fade-in`}>
            <div className="glass-card mb-8">
              <div className={styles.resultHeader}>
                <h3>Response</h3>
                <button onClick={() => { setAnswer(''); setUsage(null); }} className={styles.clearButton}>Clear</button>
              </div>
              <div className={styles.answerText}>
                {answer.split('\n').map((line, i) => (
                  <p key={i}>{line}</p>
                ))}
              </div>
            </div>

            {usage && (
              <div className={`${styles.usageCard} animate-fade-in`}>
                <div className={styles.usageHeader}>
                  <h4>Token Usage & Cost</h4>
                  <div className={styles.totalUsage}>
                    <span>Total Tokens: <strong>{usage.total_tokens}</strong></span>
                    <span>Total Cost: <strong>${usage.cost_usd.toFixed(5)}</strong></span>
                  </div>
                </div>
                <div className={styles.usageTable}>
                  <div className={styles.tableHeader}>
                    <span>Step</span>
                    <span>Model</span>
                    <span>Tokens (In/Out)</span>
                    <span>Cost</span>
                  </div>
                  {usage.calls.map((call, idx) => (
                    <div key={idx} className={styles.tableRow}>
                      <span>{call.label}</span>
                      <span>{call.model}</span>
                      <span>{call.prompt} / {call.completion}</span>
                      <span>${call.cost_usd.toFixed(5)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}

        {treeInfo && !answer && !loading && (
          <section className={`${styles.infoSection} animate-fade-in`}>
            <div className={styles.infoGrid}>
              <div className={styles.infoItem}>
                <span className={styles.infoLabel}>Total Pages</span>
                <span className={styles.infoValue}>{treeInfo.total_pages}</span>
              </div>
              <div className={styles.infoItem}>
                <span className={styles.infoLabel}>Chapters</span>
                <span className={styles.infoValue}>{treeInfo.chapters_count}</span>
              </div>
              <div className={styles.infoItem}>
                <span className={styles.infoLabel}>Leaf Sections</span>
                <span className={styles.infoValue}>{treeInfo.sections_count}</span>
              </div>
            </div>
          </section>
        )}

        {loading && !answer && (
          <div className={styles.loadingState}>
            <div className={styles.spinnerLarge}></div>
            <p>Analyzing document hierarchy...</p>
          </div>
        )}
      </div>

      <footer className={styles.footer}>
        <p>© 2026 Vectorless RAG Engine. Built for UDCPR.</p>
      </footer>
    </main>
  );
}
