// Manual browser check. Start each case on RunA with running RunB available.
// Mock A /cancel with a 950 ms delay and either a cancelled RunA or HTTP 409
// {"error":"OLD_ERROR"}. Check one POST per case. Edit the arguments below.
(async (switchRun, success) => {
  const cancel = document.querySelector('.cancel-run:enabled');
  const current = document.querySelector('.lineage-select[aria-current=true]');
  const other = document.querySelector('.lineage-select[aria-label^="RunB，"]');
  if (!cancel || !other || !current?.ariaLabel.startsWith('RunA，')) throw Error('Select running RunA first');
  cancel.click();
  cancel.click();
  if (switchRun) other.click();
  await new Promise(resolve => setTimeout(resolve, 1250));
  if (!(switchRun ? other : current).matches('[aria-current=true]')) throw Error('Selection changed');
  const text = document.body.innerText;
  if (text.includes('OLD_ERROR') !== (!switchRun && !success) ||
      text.includes('取消请求已记录') !== (!switchRun && success)) throw Error('Incorrect cancellation feedback');
  if (success && !current.ariaLabel.includes('已取消')) throw Error('RunA was not refreshed');
  if ((switchRun || !success) && !document.querySelector('.cancel-run:enabled')) throw Error('Cancel still locked');
})(true, false);
