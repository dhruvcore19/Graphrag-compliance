export type PageRoute = 'workspace' | 'documents' | 'graph' | 'activity'

export type GraphRenderMode = '3d' | '2d'

export type NodeCategory =
  | 'Contract'
  | 'Party'
  | 'Clause'
  | 'LegalConcept'
  | 'Requirement'
  | 'GoverningLaw'
  | 'Entity'

export interface HealthResponse {
  status: string
  collection: string
  qdrant_chunks: number
  qdrant_mode?: string
  neo4j_connected: boolean
  gemini_configured: boolean
  model: string
  upload_enabled?: boolean
  seed_exists?: boolean
  kg_fallback_exists?: boolean
  data_pdfs_count?: number
  python_version?: string
  errors?: Record<string, string>
}

export interface DocumentItem {
  doc_name: string
  size_kb: number
  chunk_count: number
  is_uploaded?: boolean
}

export interface UploadResponse {
  doc_name: string
  size_kb: number
  pages: number
  chunk_count: number
  graph_nodes_added: number
  graph_edges_added: number
  graph_error: string | null
}

export interface DeleteDocumentResponse {
  deleted: string
  qdrant_deleted: number
  graph_edges_deleted: number
  graph_nodes_deleted: number
  graph_cleanup_note?: string
}

export interface SourceChunk {
  rank: number
  rrf_rank: number
  rerank_score: number
  doc_name: string
  page_number: number
  text: string
}

export interface GraphFact {
  source_id: string
  source_name: string
  source_label: string
  relation: string
  target_id: string
  target_name: string
  target_label: string
  evidence: string
  doc_name: string
  page_number: number
}

export interface GraphNodeDTO {
  id: string
  name: string
  label: string
  doc_name: string
  page_number: number
}

export interface GraphEdgeDTO {
  source: string
  target: string
  relation: string
  evidence: string
  doc_name: string
  page_number: number
}

export interface SubgraphPayload {
  nodes: GraphNodeDTO[]
  edges: GraphEdgeDTO[]
}

export interface GraphResponse extends SubgraphPayload {
  source: string
}

export interface AskRequest {
  question: string
  top_k: number
  doc_name: string | null
  use_graph: boolean
}

export interface AskResponse {
  question: string
  answer: string
  model: string
  used_graph: boolean
  reranked?: boolean
  doc_filter: string | null
  keywords: string[]
  latency_ms: number
  sources: SourceChunk[]
  graph_facts: GraphFact[]
  subgraph: SubgraphPayload
}

export interface CitationRef {
  doc_name: string
  page_number: number
}

export interface ActivityEntry {
  id: string
  timestamp: string
  response: AskResponse
}

export interface UserSettings {
  defaultTopK: number
  defaultUseGraph: boolean
  defaultGraphMode: GraphRenderMode
  autoOpenInspectorOnAsk: boolean
  showHeroObject: boolean
}

export interface ToastItem {
  id: string
  tone: 'success' | 'error' | 'info'
  title: string
  message?: string
}
