// Pass credentials only to the service that consumes them.
export function filterServiceEnv(sourceEnv, name) {
  return Object.fromEntries(Object.entries(sourceEnv).filter(([key]) => {
    const upper = key.toUpperCase();
    if (name === 'web' && upper === 'PI_LLM_CONFIG_PATH') return false;
    if (!/TOKEN|API_KEY|SECRET|PASSWORD/i.test(key)) return true;
    if (name === 'api') {
      return ['API_TOKEN', 'WORKER_TOKEN', 'OPEN_SOURCE_WORKER_TOKEN', 'PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN', 'HARNESS_TOKEN'].includes(upper);
    }
    if (name === 'worker') return upper === 'WORKER_TOKEN';
    if (name === 'pi-harness') {
      // Never pass user API token or any worker token (commercial or open-source) to Pi Harness.
      if (upper === 'API_TOKEN' || upper.includes('WORKER_TOKEN')) return false;
      return true;
    }
    return false;
  }));
}
