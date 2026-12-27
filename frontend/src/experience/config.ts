export type LexGraphSection = 'workspace' | 'documents' | 'graph' | 'activity'

export const SINGLE_PAGE = true

export const SECTION_PATHS: Record<LexGraphSection, string> = {
  workspace: '/',
  documents: '/documents',
  graph: '/graph',
  activity: '/activity',
}

export const SECTION_LABELS: Record<LexGraphSection, string> = {
  workspace: 'Workspace',
  documents: 'Documents',
  graph: 'Knowledge Graph',
  activity: 'Activity',
}
