// Persists shared learning references and candidate samples through GitHub.
// Implementation notes reviewed 2026-08-30.
const crypto = require("crypto");
const fallback = require("./learning-global.json");

const REPO = "BhuvaneshN09/binlytic-state";
const FILE = "learning-global.json";
const MODEL = "openai/clip-vit-base-patch32";
const DIM = 512;

function headers(token, raw = false) {
  return {
    Authorization: `Bearer ${token}`,
    Accept: raw ? "application/vnd.github.raw+json" : "application/vnd.github+json",
    "Content-Type": "application/json",
    "User-Agent": "binlytic-learning-hub",
  };
}

function normalized(values) {
  if (!Array.isArray(values) || values.length !== DIM) throw new Error(`prototype must contain ${DIM} numbers`);
  const vector = values.map(Number);
  if (vector.some((value) => !Number.isFinite(value))) throw new Error("prototype contains an invalid number");
  const magnitude = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  if (!magnitude) throw new Error("prototype has zero length");
  return vector.map((value) => value / magnitude);
}

function cosine(left, right) {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

function weightedMerge(existing, incoming, siteId) {
  if (!existing) {
    return {
      prototype: incoming.prototype,
      count: incoming.count,
      description: incoming.description || "Shared Binlytic visual reference.",
      updated_at: new Date().toISOString(),
      source_sites: [siteId],
      model_name: MODEL,
      embedding_dim: DIM,
    };
  }
  const oldCount = Math.max(1, Number(existing.count) || 1);
  const newCount = Math.max(1, incoming.count);
  const prototype = normalized(existing.prototype.map(
    (value, index) => (value * oldCount + incoming.prototype[index] * newCount) / (oldCount + newCount),
  ));
  return {
    ...existing,
    prototype,
    count: oldCount + newCount,
    description: incoming.description || existing.description,
    updated_at: new Date().toISOString(),
    source_sites: [...new Set([...(existing.source_sites || []), siteId])].slice(-50),
    model_name: MODEL,
    embedding_dim: DIM,
  };
}

async function readStore(token) {
  const response = await fetch(`https://api.github.com/repos/${REPO}/contents/${FILE}`, { headers: headers(token) });
  if (response.status === 404) return { data: structuredClone(fallback), sha: null };
  if (!response.ok) throw new Error(`GitHub read failed: HTTP ${response.status}`);
  const metadata = await response.json();
  const data = JSON.parse(Buffer.from(metadata.content.replace(/\n/g, ""), "base64").toString("utf8"));
  return { data, sha: metadata.sha };
}

async function writeStore(token, data, sha) {
  const body = {
    message: `learning: revision ${data.revision}`,
    content: Buffer.from(JSON.stringify(data, null, 2)).toString("base64"),
    ...(sha ? { sha } : {}),
  };
  const response = await fetch(`https://api.github.com/repos/${REPO}/contents/${FILE}`, {
    method: "PUT", headers: headers(token), body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`GitHub write failed: HTTP ${response.status}`);
}

async function publicStore(token) {
  if (!token) return fallback;
  try {
    const { data } = await readStore(token);
    return data;
  } catch (_) {
    return fallback;
  }
}

function contributionFrom(body) {
  if (!body || body.model_name !== MODEL || Number(body.embedding_dim) !== DIM) {
    throw new Error("The contribution uses an incompatible CLIP model.");
  }
  const label = String(body.label || "").trim().slice(0, 100);
  const siteId = String(body.site_id || "").trim().slice(0, 100);
  if (!label || !siteId) throw new Error("label and site_id are required");
  return {
    id: crypto.randomUUID(), label, site_id: siteId,
    bin_id: String(body.bin_id || "").slice(0, 100),
    trust: body.trust === "human_reviewed" ? "human_reviewed" : "auto_cluster",
    prototype: normalized(body.prototype),
    count: Math.min(100, Math.max(1, Number(body.count) || 1)),
    description: String(body.description || "").slice(0, 300),
    observed_destination: String(body.observed_destination || "UNKNOWN").slice(0, 20),
    created_at: new Date().toISOString(),
  };
}

function applyContribution(store, contribution) {
  store.references ||= {};
  store.pending_contributions ||= [];
  let promoted = contribution.trust === "human_reviewed";
  if (!promoted) {
    store.pending_contributions.push(contribution);
    const related = store.pending_contributions.filter((item) =>
      item.label === contribution.label && cosine(item.prototype, contribution.prototype) >= 0.90,
    );
    promoted = new Set(related.map((item) => item.site_id)).size >= 2;
    if (promoted) {
      const combined = related.reduce((current, item) => weightedMerge(current, item, item.site_id), null);
      store.references[contribution.label] = weightedMerge(store.references[contribution.label], combined, contribution.site_id);
      const used = new Set(related.map((item) => item.id));
      store.pending_contributions = store.pending_contributions.filter((item) => !used.has(item.id));
    }
  } else {
    store.references[contribution.label] = weightedMerge(store.references[contribution.label], contribution, contribution.site_id);
  }
  store.pending_contributions = store.pending_contributions.slice(-500);
  store.schema_version = 1;
  store.model_name = MODEL;
  store.embedding_dim = DIM;
  store.revision = (Number(store.revision) || 0) + 1;
  store.updated_at = new Date().toISOString();
  return promoted;
}

module.exports = async (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  const token = process.env.LEARNING_REPO_TOKEN || process.env.STATE_REPO_TOKEN;
  if (req.method === "GET") {
    const store = await publicStore(token);
    return res.status(200).json({
      schema_version: store.schema_version || 1,
      model_name: store.model_name || MODEL,
      embedding_dim: store.embedding_dim || DIM,
      revision: store.revision || 0,
      updated_at: store.updated_at || null,
      references: store.references || {},
      pending_count: (store.pending_contributions || []).length,
    });
  }
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const supplied = String(req.headers.authorization || "").replace(/^Bearer\s+/i, "");
  if (!process.env.BINLYTIC_LEARNING_KEY || supplied !== process.env.BINLYTIC_LEARNING_KEY) {
    return res.status(401).json({ error: "Invalid learning key" });
  }
  if (!token) return res.status(503).json({ error: "Learning repository token is not configured" });
  try {
    const requestBody = typeof req.body === "string" ? JSON.parse(req.body) : req.body;
    const contribution = contributionFrom(requestBody);
    const { data, sha } = await readStore(token);
    const promoted = applyContribution(data, contribution);
    await writeStore(token, data, sha);
    return res.status(201).json({ ok: true, promoted, revision: data.revision, label: contribution.label });
  } catch (error) {
    return res.status(400).json({ error: error.message || String(error) });
  }
};
