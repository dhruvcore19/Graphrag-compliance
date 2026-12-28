import type {
  AskRequest,
  AskResponse,
  DeleteDocumentResponse,
  DocumentItem,
  GraphResponse,
  HealthResponse,
  UploadResponse,
} from './types'

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const body = (await res.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      // Keep HTTP status fallback when response is not JSON
    }
    throw new Error(detail)
  }
  return (await res.json()) as T
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health')
}

export async function fetchDocuments(): Promise<DocumentItem[]> {
  const data = await requestJson<{ documents: DocumentItem[] }>('/api/documents')
  return data.documents
}

export function fetchGraph(
  docName: string | null = null,
  limit = 150,
): Promise<GraphResponse> {
  const params = new URLSearchParams()
  if (docName) params.set('doc_name', docName)
  params.set('limit', String(limit))
  return requestJson<GraphResponse>(`/api/graph?${params.toString()}`)
}

export function askQuestion(payload: AskRequest): Promise<AskResponse> {
  return requestJson<AskResponse>('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function uploadContract(
  file: File,
  extractGraph = false,
): Promise<UploadResponse> {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('extract_graph', String(extractGraph))
  return requestJson<UploadResponse>('/api/upload', {
    method: 'POST',
    body: formData,
  })
}

export function deleteDocument(docName: string): Promise<DeleteDocumentResponse> {
  return requestJson<DeleteDocumentResponse>(
    `/api/documents/${encodeURIComponent(docName)}`,
    { method: 'DELETE' },
  )
}

export function buildPdfUrl(docName: string, pageNumber?: number): string {
  const base = `/api/pdf/${encodeURIComponent(docName)}`
  const page = pageNumber && pageNumber > 0 ? pageNumber : undefined
  return page ? `${base}#page=${page}` : base
}

/**
 * Produces a concise readable label from EDGAR-style contract filenames.
 * E.g. "CreditcardscomInc_20070810_S-1_EX-10.33_362297_EX-10.33_Affiliate Agreement.pdf"
 *   -> "Creditcardscom"
 */
export function shortDocName(docName: string): string {
  const withoutExt = docName.replace(/\.pdf$/i, '')
  const firstSegment = withoutExt.split('_')[0] ?? withoutExt
  return firstSegment.replace(/Inc$/i, '').replace(/Corp$/i, '') || firstSegment
}

/**
 * Formats an EDGAR-style filename into a slightly fuller display title without fabricating data.
 */
export function formatDocSubtitle(docName: string): string {
  const withoutExt = docName.replace(/\.pdf$/i, '')
  const parts = withoutExt.split('_')
  if (parts.length < 3) return docName
  const rawDate = parts[1] ?? ''
  const datePart =
    /^\d{8}$/.test(rawDate)
      ? `${rawDate.slice(0, 4)}-${rawDate.slice(4, 6)}-${rawDate.slice(6, 8)}`
      : ''
  const filing = parts[2] ?? ''
  const exhibit = parts[3] ?? ''
  return [filing, exhibit, datePart].filter(Boolean).join(' · ')
}

export function formatFileSize(sizeKb: number): string {
  if (sizeKb >= 1024) return `${(sizeKb / 1024).toFixed(2)} MB`
  return `${sizeKb.toFixed(1)} KB`
}

export function formatLatency(ms: number): string {
  if (ms < 1000) return `${ms} ms`
  return `${(ms / 1000).toFixed(2)}s`
}

export const NODE_CATEGORY_META: Record<
  string,
  { color: string; bg: string; border: string; text: string; label: string }
> = {
  Contract: {
    color: '#141A2B',
    bg: '#FFFFFF',
    border: '#141A2B',
    text: '#141A2B',
    label: 'Contract',
  },
  Party: {
    color: '#0F8F6B',
    bg: '#E6F7F1',
    border: '#0F8F6B',
    text: '#003828',
    label: 'Party',
  },
  Clause: {
    color: '#1F6FEB',
    bg: '#EDF0FF',
    border: '#1F6FEB',
    text: '#002D6D',
    label: 'Clause',
  },
  LegalConcept: {
    color: '#B8893B',
    bg: '#FFEEDA',
    border: '#B8893B',
    text: '#432C00',
    label: 'Legal Concept',
  },
  Requirement: {
    color: '#C4623F',
    bg: '#FCEEE8',
    border: '#C4623F',
    text: '#5C210E',
    label: 'Requirement',
  },
  GoverningLaw: {
    color: '#4F586B',
    bg: '#EFECE4',
    border: '#D8D2C5',
    text: '#141A2B',
    label: 'Governing Law',
  },
  Entity: {
    color: '#6F7787',
    bg: '#EFECE4',
    border: '#D8D2C5',
    text: '#4F586B',
    label: 'Entity',
  },
}

export function getCategoryMeta(label: string) {
  return NODE_CATEGORY_META[label] ?? NODE_CATEGORY_META.Entity
}
