require('dotenv').config();
const express = require('express');
const multer = require('multer');
const fs = require('fs');
const path = require('path');
const cors = require('cors');
const mammoth = require('mammoth');
const pdf = require('pdf-parse');
const unzipper = require('unzipper');
const { XMLParser } = require('fast-xml-parser');
const bodyParser = require('body-parser');
const OpenAI = require('openai');
const { GoogleAuth } = require('google-auth-library');
const fetch = require('node-fetch');

const app = express();
// ensure uploads directory exists
const UPLOAD_DIR = path.join(__dirname, 'uploads');
if (!fs.existsSync(UPLOAD_DIR)) fs.mkdirSync(UPLOAD_DIR, { recursive: true });
const upload = multer({ dest: UPLOAD_DIR });

// Explicitly allow OPTIONS on /upload to satisfy CORS preflight from browsers
app.use(cors());
// Simple request logger to help debug uploads and preflight calls
app.use((req, res, next) => {
  console.log(new Date().toISOString(), req.method, req.url);
  next();
});

// Ensure preflight gets the correct CORS headers even if something else handles OPTIONS
app.use((req, res, next) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET,POST,OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (req.method === 'OPTIONS') return res.sendStatus(200);
  next();
});

app.use(bodyParser.json());
app.use(express.static(path.join(__dirname, 'public')));

const OPENAI_KEY = process.env.OPENAI_API_KEY;
const CHAT_PROVIDER = (process.env.CHAT_PROVIDER || 'openai').toLowerCase(); // 'openai' or 'google'

if (CHAT_PROVIDER === 'openai' && !OPENAI_KEY) {
  console.warn('Warning: OPENAI_API_KEY not set. Set it in .env to enable OpenAI calls.');
}

let openai = null;
if (CHAT_PROVIDER === 'openai') {
  if (OPENAI_KEY) {
    openai = new OpenAI({ apiKey: OPENAI_KEY });
  } else {
    console.warn('CHAT_PROVIDER=openai but OPENAI_API_KEY not set. OpenAI calls will fail until you set the key.');
  }
}

// Google auth (for Vertex AI) - will be used if CHAT_PROVIDER=google
const googleAuth = new GoogleAuth();

async function googleAccessToken() {
  const client = await googleAuth.getClient();
  const scope = 'https://www.googleapis.com/auth/cloud-platform';
  const accessToken = await client.getAccessToken();
  return accessToken?.token;
}

// Vertex AI helper: embeddings and generation (REST)
async function googleEmbedText(text) {
  const token = await googleAccessToken();
  if (!token) throw new Error('No Google access token');
  // Vertex AI embedding endpoint: v1/projects/{project}/locations/{location}/embeddings:generate
  const project = process.env.GOOGLE_PROJECT_ID;
  const location = process.env.GOOGLE_LOCATION || 'us-central1';
  const model = process.env.GOOGLE_EMBEDDING_MODEL || 'textembedding-gecko@001';
  const url = `https://us-central1-aiplatform.googleapis.com/v1/projects/${project}/locations/${location}/models/${model}:embedText`;
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ instances: [{ content: text }] }),
  });
  if (!resp.ok) {
    const t = await resp.text();
    throw new Error('Google embedding error: ' + t);
  }
  const j = await resp.json();
  // parse vector - format may vary; pick first
  const vec = j?.predictions?.[0]?.embedding || j?.predictions?.[0];
  return vec;
}

async function googleGenerate(prompt) {
  const token = await googleAccessToken();
  if (!token) throw new Error('No Google access token');
  const project = process.env.GOOGLE_PROJECT_ID;
  const location = process.env.GOOGLE_LOCATION || 'us-central1';
  const model = process.env.GOOGLE_CHAT_MODEL || 'chat-bison';
  const url = `https://us-central1-aiplatform.googleapis.com/v1/projects/${project}/locations/${location}/models/${model}:predict`;
  const body = { instances: [{ content: prompt }], parameters: {} };
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const t = await resp.text();
    throw new Error('Google generate error: ' + t);
  }
  const j = await resp.json();
  // try to extract text
  const out = j?.predictions?.[0]?.content || JSON.stringify(j);
  return out;
}

// Vector store with persistence
const DATA_DIR = path.join(__dirname, 'data');
const CHUNKS_DIR = path.join(DATA_DIR, 'chunks');
const EMBEDDINGS_DIR = path.join(DATA_DIR, 'embeddings');

// Ensure data directories exist
[DATA_DIR, CHUNKS_DIR, EMBEDDINGS_DIR].forEach(dir => {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
});

// In-memory vector store: array of {id, text, embedding, source}
let vectorStore = [];

// Load stored chunks and embeddings on startup
function loadStoredData() {
  try {
    const files = fs.readdirSync(CHUNKS_DIR);
    for (const file of files) {
      if (!file.endsWith('.json')) continue;
      const chunkPath = path.join(CHUNKS_DIR, file);
      const embeddingPath = path.join(EMBEDDINGS_DIR, file);
      
      try {
        const chunkData = JSON.parse(fs.readFileSync(chunkPath, 'utf8'));
        let embedding = null;
        if (fs.existsSync(embeddingPath)) {
          embedding = JSON.parse(fs.readFileSync(embeddingPath, 'utf8'));
        }
        vectorStore.push({ ...chunkData, embedding });
      } catch (e) {
        console.error(`Error loading chunk ${file}:`, e);
      }
    }
    console.log(`Loaded ${vectorStore.length} chunks from storage`);
  } catch (e) {
    console.error('Error loading stored data:', e);
    vectorStore = [];
  }
}

// Save chunk and its embedding to disk
function saveChunkData(chunk) {
  try {
    const fileName = `${chunk.id}.json`;
    // Save chunk data without embedding
    const chunkData = { ...chunk };
    delete chunkData.embedding;
    fs.writeFileSync(
      path.join(CHUNKS_DIR, fileName),
      JSON.stringify(chunkData, null, 2)
    );
    
    // Save embedding separately if it exists
    if (chunk.embedding) {
      fs.writeFileSync(
        path.join(EMBEDDINGS_DIR, fileName),
        JSON.stringify(chunk.embedding)
      );
    }
  } catch (e) {
    console.error(`Error saving chunk ${chunk.id}:`, e);
  }
}

// Delete chunk data from disk
function deleteChunkData(chunkId) {
  try {
    const fileName = `${chunkId}.json`;
    const chunkPath = path.join(CHUNKS_DIR, fileName);
    const embeddingPath = path.join(EMBEDDINGS_DIR, fileName);
    
    if (fs.existsSync(chunkPath)) fs.unlinkSync(chunkPath);
    if (fs.existsSync(embeddingPath)) fs.unlinkSync(embeddingPath);
  } catch (e) {
    console.error(`Error deleting chunk ${chunkId}:`, e);
  }
}

function cosineSim(a, b) {
  const dot = a.reduce((s, v, i) => s + v * b[i], 0);
  const na = Math.sqrt(a.reduce((s, v) => s + v * v, 0));
  const nb = Math.sqrt(b.reduce((s, v) => s + v * v, 0));
  return dot / (na * nb);
}

// Load stored data on startup
loadStoredData();

// Text-only mode: no embeddings, simple text search
async function embedText(text) {
  console.log('Running in text-only mode (no AI APIs)');
  return null;
}

function splitText(text, maxLen = 800) {
  // Enhanced splitter that preserves logical sections and their hierarchy
  const sections = text.split(/(?:\r?\n){3,}/).map(s => s.trim()).filter(Boolean); // Split by 2+ blank lines for major sections
  const chunks = [];
  
  for (const section of sections) {
    const paragraphs = section.split(/\r?\n\r?\n/).map(p => p.trim()).filter(Boolean);
    
    for (const p of paragraphs) {
      if (p.length <= maxLen) {
        chunks.push(p);
      } else {
        // Split long paragraphs by sentences while trying to preserve context
        const sentences = p.match(/[^.!?]+[.!?]+/g) || [p];
        let cur = '';
        let curContext = '';
        
        for (const s of sentences) {
          if ((curContext + ' ' + s).length > maxLen) {
            if (cur) chunks.push(cur.trim());
            cur = s;
            curContext = s;
          } else {
            cur += ' ' + s;
            curContext = cur;
          }
        }
        if (cur) chunks.push(cur.trim());
      }
    }
    // Add a section marker if this isn't the last section
    if (section !== sections[sections.length - 1]) {
      chunks.push('---SECTION_BREAK---');
    }
  }
  return chunks;
}

async function extractTextFromFile(filePath, mimetype, originalname) {
  const ext = path.extname(originalname).toLowerCase();
  const buffer = fs.readFileSync(filePath);
  try {
    if (ext === '.pdf' || mimetype === 'application/pdf') {
      const data = await pdf(buffer);
      return data.text;
    }
    if (ext === '.docx' || mimetype === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document') {
      const result = await mammoth.extractRawText({ buffer });
      return result.value;
    }
    if (ext === '.pptx' || mimetype === 'application/vnd.openxmlformats-officedocument.presentationml.presentation') {
      // unzip pptx and read slide xmls
      const entries = [];
      const directory = await unzipper.Open.file(filePath);
      const slideFiles = directory.files.filter(f => f.path.startsWith('ppt/slides/slide'));
      const parser = new XMLParser({ ignoreAttributes: false });
      for (const f of slideFiles) {
        try {
          const content = await f.buffer();
          const xml = content.toString('utf8');
          const obj = parser.parse(xml);
          // traverse to get text nodes
          const texts = [];
          function walk(node) {
            if (!node || typeof node !== 'object') return;
            for (const k of Object.keys(node)) {
              if (k === 'a:t') {
                if (Array.isArray(node[k])) texts.push(...node[k]); else texts.push(node[k]);
              } else {
                walk(node[k]);
              }
            }
          }
          walk(obj);
          entries.push(texts.join(' '));
        } catch (e) {
          console.error('pptx slide parse err', e.message || e);
        }
      }
      return entries.join('\n\n');
    }
  } catch (e) {
    console.error('extract error', e);
    return '';
  }
  // fallback: try utf8
  return buffer.toString('utf8');
}

// handle preflight explicitly for upload
app.options('/upload', (req, res) => {
  console.log('OPTIONS /upload');
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  res.sendStatus(200);
});

app.post('/upload', upload.single('file'), async (req, res) => {
  try {
    console.log('/upload received request');
    const file = req.file;
    console.log('uploaded file metadata:', file);
    if (!file) return res.status(400).json({ error: 'no file' });
    const text = await extractTextFromFile(file.path, file.mimetype, file.originalname);
    const chunks = splitText(text, 800);
    const source = file.originalname;
    
    // Delete existing chunks for this file
    vectorStore = vectorStore.filter(v => {
      if (v.source === source) {
        deleteChunkData(v.id);
        return false;
      }
      return true;
    });
    
    // Add new chunks
    for (let i = 0; i < chunks.length; i++) {
      const chunkText = chunks[i];
      const chunk = { 
        id: `${file.filename}-${i}`, 
        text: chunkText, 
        embedding: null, 
        source, 
        idx: i,
        timestamp: Date.now() 
      };
      
      try {
        chunk.embedding = await embedText(chunkText);
      } catch (e) {
        console.error('embedding error', e.message || e);
      }
      
      vectorStore.push(chunk);
      saveChunkData(chunk);
    }
    
    res.json({ 
      ok: true, 
      chunks: chunks.length,
      source,
      timestamp: Date.now()
    });
  } catch (err) {
    console.error('/upload error', err);
    res.status(500).json({ error: 'upload failed', detail: String(err) });
  }
});

// health endpoint for quick diagnostics
app.get('/health', (req, res) => {
  const stats = {
    ok: true,
    provider: CHAT_PROVIDER,
    openaiConfigured: !!(openai),
    openaiKeyPresent: !!OPENAI_KEY,
    indexedDocs: Object.keys(vectorStore.reduce((acc, v) => (acc[v.source] = 1, acc), {})).length,
    totalChunks: vectorStore.length,
    storageStats: {
      chunks: fs.readdirSync(CHUNKS_DIR).length,
      embeddings: fs.readdirSync(EMBEDDINGS_DIR).length
    }
  };
  res.json(stats);
});

// Endpoint to manage data
app.post('/manage-data', async (req, res) => {
  const { action } = req.body;
  
  try {
    switch (action) {
      case 'backup':
        const backupFile = path.join(DATA_DIR, `backup-${Date.now()}.json`);
        fs.writeFileSync(backupFile, JSON.stringify(vectorStore, null, 2));
        res.json({ ok: true, file: backupFile });
        break;
        
      case 'restore':
        const { file } = req.body;
        if (!file || !fs.existsSync(file)) {
          return res.status(400).json({ error: 'Backup file not found' });
        }
        const data = JSON.parse(fs.readFileSync(file, 'utf8'));
        vectorStore = data;
        // Re-save all chunks to ensure consistency
        for (const chunk of vectorStore) {
          saveChunkData(chunk);
        }
        res.json({ ok: true, chunks: vectorStore.length });
        break;
        
      case 'clear':
        // Clear memory
        vectorStore = [];
        // Clear storage
        fs.readdirSync(CHUNKS_DIR).forEach(f => fs.unlinkSync(path.join(CHUNKS_DIR, f)));
        fs.readdirSync(EMBEDDINGS_DIR).forEach(f => fs.unlinkSync(path.join(EMBEDDINGS_DIR, f)));
        res.json({ ok: true });
        break;
        
      default:
        res.status(400).json({ error: 'Invalid action' });
    }
  } catch (e) {
    res.status(500).json({ error: String(e) });
  }
});

// reindex: scan uploads directory and index files (create embeddings)
app.post('/reindex', async (req, res) => {
  try {
    const files = fs.readdirSync(UPLOAD_DIR);
    let totalChunks = 0;
    for (const f of files) {
      const filePath = path.join(UPLOAD_DIR, f);
      // try to find original filename - multer stores originalname in memory only, so use filename mapping
      const stat = fs.statSync(filePath);
      if (!stat.isFile()) continue;
      // attempt to use stored original name if available (none) else use the stored filename
      const originalname = f; // best-effort
      const text = await extractTextFromFile(filePath, '', originalname);
      const chunks = splitText(text, 800);
      for (let i = 0; i < chunks.length; i++) {
        const chunkText = chunks[i];
        let embedding = null;
        try {
          embedding = await embedText(chunkText);
        } catch (e) {
          console.error('reindex embedding error', e.message || e);
        }
        vectorStore.push({ id: `${f}-${i}`, text: chunkText, embedding, source: originalname, idx: i });
        totalChunks++;
      }
    }
    res.json({ ok: true, totalChunks });
  } catch (e) {
    console.error('reindex error', e);
    res.status(500).json({ ok: false, error: String(e) });
  }
});

app.get('/files', (req, res) => {
  // return list of sources
  const files = {};
  for (const v of vectorStore) files[v.source] = (files[v.source] || 0) + 1;
  res.json(Object.entries(files).map(([name, count]) => ({ name, count })));
});

app.post('/query', async (req, res) => {
  const { q } = req.body;
  if (!q) return res.status(400).json({ error: 'no query' });
  // embed query
  let qemb = null;
  try {
    qemb = await embedText(q);
  } catch (e) {
    console.error('embed query error', e.message || e);
  }
  // score - fallback to improved text matching when embeddings disabled
  // normalize (NFD) + remove diacritics, lowercase, trim
  const normalizeText = (s) => {
    if (!s) return '';
    try {
      // remove combining marks (diacritics)
      return s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/\s+/g, ' ').trim();
    } catch (e) {
      // fallback if environment doesn't support Unicode property escapes
      return s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/\s+/g, ' ').trim();
    }
  };

  const tokenize = (s) => {
    if (!s) return [];
    try {
      const m = s.match(/\p{L}+/gu);
      return m || [];
    } catch (e) {
      return s.split(/[^\p{L}]+/u).filter(Boolean);
    }
  };

  const nq = normalizeText(q || '');
  const qTokens = tokenize(nq);

  const scored = vectorStore.map(v => {
    if (v.embedding && qemb) {
      return { ...v, score: cosineSim(v.embedding, qemb) };
    } else {
      const chunkText = String(v.text || '');
      const cn = normalizeText(chunkText);
      let score = 0;
      if (!nq) score = 0;
      else if (cn.includes(nq)) {
        // exact normalized substring => strong match
        score = 1.0;
      } else {
        const cTokens = tokenize(cn);
        if (qTokens.length && cTokens.length) {
          const set = new Set(cTokens);
          let common = 0;
          for (const t of qTokens) if (set.has(t)) common++;
          score = common / qTokens.length; // fraction of query tokens found in chunk
        } else {
          // fallback substring check on first query token
          const first = qTokens[0] || '';
          score = first && cn.includes(first) ? 0.5 : 0;
        }
      }
      return { ...v, score };
    }
  }).sort((a, b) => b.score - a.score).slice(0, 6);

  // build context
  const contextText = scored.map(s => `Source: ${s.source} (chunk ${s.idx})\n${s.text}`).join('\n\n---\n\n');

  // Text-only mode: return relevant chunks without AI
  let answer = '';
  try {
    if (scored.length === 0) {
      answer = "Xin lỗi, tôi không tìm thấy thông tin liên quan đến câu hỏi của bạn trong các tài liệu đã tải lên.";
    } else {
      // Adjust thresholds based on query type
      const isGeneralQuery = /nội dung|tóm tắt|summary|content|about|những gì|gì|what|tell me about/i.test(q);
      const RELEVANCE_THRESHOLD = isGeneralQuery ? 0.1 : 0.3; // Lower threshold for general queries
      
      // Group matches by source and section
      const matchesBySource = {};
      scored.forEach(match => {
        if (match.score >= RELEVANCE_THRESHOLD) {
          if (!matchesBySource[match.source]) {
            matchesBySource[match.source] = [];
          }
          matchesBySource[match.source].push(match);
        }
      });

      if (Object.keys(matchesBySource).length === 0) {
        answer = "Xin lỗi, câu hỏi của bạn không có nội dung nào thực sự liên quan trong các tài liệu đã tải lên. Vui lòng thử câu hỏi khác hoặc điều chỉnh lại câu hỏi của bạn.";
      } else {
        if (isGeneralQuery) {
          answer = "Tổng quan nội dung từ các tài liệu:\n\n";
          for (const [source, matches] of Object.entries(matchesBySource)) {
            answer += `=== ${source} ===\n`;
            
            // Sort matches by index to maintain document order
            matches.sort((a, b) => a.idx - b.idx);
            
            let currentSection = [];
            matches.forEach(match => {
              if (match.text === '---SECTION_BREAK---') {
                if (currentSection.length > 0) {
                  answer += currentSection.join('\n') + '\n\n';
                  currentSection = [];
                }
              } else {
                currentSection.push(match.text);
              }
            });
            
            if (currentSection.length > 0) {
              answer += currentSection.join('\n') + '\n\n';
            }
          }
        } else {
          answer = "Thông tin liên quan từ tài liệu:\n\n";
          for (const [source, matches] of Object.entries(matchesBySource)) {
            answer += `=== ${source} ===\n`;
            matches.sort((a, b) => b.score - a.score) // Sort by relevance
              .forEach(match => {
                if (match.text !== '---SECTION_BREAK---') {
                  answer += `[Đoạn ${match.idx}, độ liên quan: ${match.score.toFixed(3)}]:\n${match.text}\n\n`;
                }
              });
          }
        }
      }
    }
  } catch (e) {
    console.error('chat error', e.message || e);
    answer = 'Error processing search: ' + (e.message || String(e));
  }

  res.json({ answer, matches: scored.map(s => ({ source: s.source, idx: s.idx, score: s.score })) });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Server listening on http://localhost:${PORT}`))
  .on('error', (err) => {
    if (err.code === 'EADDRINUSE') {
      console.error(`Port ${PORT} is in use. Try:\n1. Set different port in .env (PORT=3001)\n2. Or kill process using port ${PORT}`);
    } else {
      console.error('Server error:', err);
    }
  });
