import type { ActivityEntry, UserSettings } from '../types'

const ACTIVITY_KEY = 'lexgraph.activity.v1'
const SETTINGS_KEY = 'lexgraph.settings.v1'
const MAX_ACTIVITY = 30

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
    return parsed.slice(0, MAX_ACTIVITY) as ActivityEntry[]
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
