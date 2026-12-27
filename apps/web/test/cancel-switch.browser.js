// On a fresh workbench with running A and B, mock A /cancel with a 950 ms
// delay. Run once with a 409 {"error":"OLD_ERROR"} and once with success.
// Check the mock receives one POST and only A is updated on success.
(async () => {
  const cancel = document.querySelector('.cancel-run');
  const other = document.querySelector('.lineage-select[aria-label^="RunB，"]');
  if (!cancel || cancel.disabled || !other || other.matches('[aria-current=true]')) throw Error('Select running RunA first');
  cancel.click();
  cancel.click();
  other.click();
  await new Promise(resolve => setTimeout(resolve, 1250));
  if (!other.matches('[aria-current=true]') || !document.querySelector('.cancel-run:enabled')) throw Error('RunB unavailable');
  if (/OLD_ERROR|取消请求已记录/.test(document.body.innerText)) throw Error('RunA cancellation feedback leaked into RunB');
})();
