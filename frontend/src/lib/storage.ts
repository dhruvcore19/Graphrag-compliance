import type {
  ActivityEntry,
  AskResponse,
  GraphEdgeDTO,
  GraphFact,
  GraphNodeDTO,
  SourceChunk,
  UserSettings,
} from '../types'

const ACTIVITY_KEY = 'lexgraph.activity.v1'
const SETTINGS_KEY = 'lexgraph.settings.v1'
const MAX_ACTIVITY = 30

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function isSourceChunk(value: unknown): value is SourceChunk {
  return (
    isRecord(value) &&
    isFiniteNumber(value.rank) &&
    isFiniteNumber(value.rrf_rank) &&
    isFiniteNumber(value.rerank_score) &&
    typeof value.doc_name === 'string' &&
    isFiniteNumber(value.page_number) &&
    typeof value.text === 'string'
  )
}

function isGraphFact(value: unknown): value is GraphFact {
  return (
    isRecord(value) &&
    typeof value.source_id === 'string' &&
    typeof value.source_name === 'string' &&
    typeof value.source_label === 'string' &&
    typeof value.relation === 'string' &&
    typeof value.target_id === 'string' &&
    typeof value.target_name === 'string' &&
    typeof value.target_label === 'string' &&
    typeof value.evidence === 'string' &&
    typeof value.doc_name === 'string' &&
    isFiniteNumber(value.page_number)
  )
}

function isGraphNode(value: unknown): value is GraphNodeDTO {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    typeof value.name === 'string' &&
    typeof value.label === 'string' &&
    typeof value.doc_name === 'string' &&
    isFiniteNumber(value.page_number)
  )
}

function isGraphEdge(value: unknown): value is GraphEdgeDTO {
  return (
    isRecord(value) &&
    typeof value.source === 'string' &&
    typeof value.target === 'string' &&
    typeof value.relation === 'string' &&
    typeof value.evidence === 'string' &&
    typeof value.doc_name === 'string' &&
    isFiniteNumber(value.page_number)
  )
}

function isAskResponse(value: unknown): value is AskResponse {
  return (
    isRecord(value) &&
    typeof value.question === 'string' &&
    typeof value.answer === 'string' &&
    typeof value.model === 'string' &&
    typeof value.used_graph === 'boolean' &&
    (value.reranked === undefined || typeof value.reranked === 'boolean') &&
    (value.doc_filter === null || typeof value.doc_filter === 'string') &&
    Array.isArray(value.keywords) &&
    value.keywords.every((keyword) => typeof keyword === 'string') &&
    isFiniteNumber(value.latency_ms) &&
    Array.isArray(value.sources) &&
    value.sources.every(isSourceChunk) &&
    Array.isArray(value.graph_facts) &&
    value.graph_facts.every(isGraphFact) &&
    isRecord(value.subgraph) &&
    Array.isArray(value.subgraph.nodes) &&
    value.subgraph.nodes.every(isGraphNode) &&
    Array.isArray(value.subgraph.edges) &&
    value.subgraph.edges.every(isGraphEdge)
  )
}

function isActivityEntry(value: unknown): value is ActivityEntry {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    typeof value.timestamp === 'string' &&
    isAskResponse(value.response)
  )
}

export const DEFAULT_SETTINGS: UserSettings = {
  defaultTopK: 4,
  defaultUseGraph: true,
  defaultGraphMode: '3d',
  autoOpenInspectorOnAsk: true,
  showHeroObject: true,
}

export function loadActivity(): ActivityEntry[] {
  try {
    const raw = window.localStorage.getItem(ACTIVITY_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) return []
    return parsed.filter(isActivityEntry).slice(0, MAX_ACTIVITY)
  } catch {
    return []
  }
}

export function saveActivity(entries: ActivityEntry[]): void {
  try {
    window.localStorage.setItem(
      ACTIVITY_KEY,
      JSON.stringify(entries.slice(0, MAX_ACTIVITY)),
    )
  } catch {
    // Ignore quota/storage errors
  }
}

export function loadSettings(): UserSettings {
  try {
    const raw = window.localStorage.getItem(SETTINGS_KEY)
    if (!raw) return DEFAULT_SETTINGS
    const parsed = JSON.parse(raw) as Partial<UserSettings>
    return {
      defaultTopK:
        typeof parsed.defaultTopK === 'number' && parsed.defaultTopK >= 1 && parsed.defaultTopK <= 8
          ? parsed.defaultTopK
          : DEFAULT_SETTINGS.defaultTopK,
      defaultUseGraph:
        typeof parsed.defaultUseGraph === 'boolean'
          ? parsed.defaultUseGraph
          : DEFAULT_SETTINGS.defaultUseGraph,
      defaultGraphMode:
        parsed.defaultGraphMode === '2d' || parsed.defaultGraphMode === '3d'
          ? parsed.defaultGraphMode
          : DEFAULT_SETTINGS.defaultGraphMode,
      autoOpenInspectorOnAsk:
        typeof parsed.autoOpenInspectorOnAsk === 'boolean'
          ? parsed.autoOpenInspectorOnAsk
          : DEFAULT_SETTINGS.autoOpenInspectorOnAsk,
      showHeroObject:
        typeof parsed.showHeroObject === 'boolean'
          ? parsed.showHeroObject
          : DEFAULT_SETTINGS.showHeroObject,
    }
  } catch {
    return DEFAULT_SETTINGS
  }
}

export function saveSettings(settings: UserSettings): void {
  try {
    window.localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings))
  } catch {
    // Ignore storage errors
  }
}
