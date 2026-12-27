export type LexGraphTheme = 'light' | 'dark'

const THEME_KEY = 'lexgraph.theme'

export function getInitialTheme(): LexGraphTheme {
  try {
    const saved = window.localStorage.getItem(THEME_KEY)
    if (saved === 'light' || saved === 'dark') return saved
  } catch {
    // The app remains usable when storage is unavailable.
  }
  return 'light'
}

export function applyTheme(theme: LexGraphTheme): void {
  document.documentElement.dataset.theme = theme
  try {
    window.localStorage.setItem(THEME_KEY, theme)
  } catch {
    // The app remains usable when storage is unavailable.
  }
}
