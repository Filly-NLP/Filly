export function createAnalysisUiState() {
  return {
    result: null,
    submittedText: null,
    loading: false,
    stale: false,
  }
}

export function transitionAnalysisUiState(state, action) {
  switch (action.type) {
    case 'input-edited':
      return {
        ...state,
        loading: false,
        stale: Boolean(state.result),
      }
    case 'check-started':
      return {
        result: null,
        submittedText: null,
        loading: true,
        stale: false,
      }
    case 'check-succeeded':
      return {
        result: action.result,
        submittedText: action.text,
        loading: false,
        stale: false,
      }
    case 'check-failed':
      return {
        result: null,
        submittedText: null,
        loading: false,
        stale: false,
      }
    default:
      return state
  }
}
