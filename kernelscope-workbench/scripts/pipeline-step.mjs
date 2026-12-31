// A pre-sliced PP step may contain many identical layer groups. Only trust
// a unique transfer at the corresponding edge, allowing adjacent bookkeeping.
/** @param {{type: string}[]} sorted */
export function singlePipelineStep(sorted) {
  let send = -1, receive = -1;
  for (let i = 0; i < sorted.length; i++) {
    const type = sorted[i].type;
    if (/^hcom_send_?$/i.test(type)) {
      if (send !== -1) return false;
      send = i;
    } else if (/^hcom_receive_?$/i.test(type)) {
      if (receive !== -1) return false;
      receive = i;
    }
  }
  const edge = 3;
  return (send !== -1 || receive !== -1)
    && (send === -1 || send >= sorted.length - edge)
    && (receive === -1 || receive < edge);
}
