"""AsyncHiFT: run the HiFT of the live speech path in its own thread, overlapping the next WRITE (LIV-013).

Upstream SlidingSpeechDecoder calls, in the Talker's thread, `pcm = self.hift.feed(new_mel, finalize=..,
flush_tail=..)` once per Flow block and hands pcm to `emit`; at the end of a WRITE / utterance it checks
`self.hift.total_samples` against the committed mel.  The Talker therefore waits for every HiFT call (LIV-011
chain arm: HiFT(CPU) ~35 % of a WRITE).  Nothing in the decoder reads HiFT's output or state back -- the Flow
window, the mel history and the token history are independent of the vocoder -- so the HiFT calls can be deferred:

    dec = SlidingSpeechDecoder(...)
    dec.hift = AsyncHiFT(dec.hift, emit=real_emit)     # the decoder's own emit then only receives empty arrays

  * feed() clones the mel block, queues (mel, finalize, flush_tail) and returns an empty (B, 0) array at once.
    ONE worker thread runs the wrapped BoundedCausalHiFT.feed calls in exactly the submission order with the same
    arguments -> F0 / phase / noise-position state, crops, flush_tail / finalize boundaries and the emitted
    samples are identical to the serial path (tests/test_liv013.py checks the wav bit for bit); real_emit
    receives the pcm in order, from the worker thread.
  * total_samples is the PROMISED count: after a feed with flush_tail / finalize every committed mel frame will
    be rendered, i.e. total_frames x samples_per_frame -- exactly what the decoder's end-of-WRITE check compares
    with.  The worker verifies the real count after each such call; a mismatch (or any exception) is re-raised in
    the caller's thread on the next feed() / drain().
  * max_pending bounds the queue (default 4 blocks ~ 2 WRITEs): if HiFT falls behind, feed() blocks (the wait is
    reported in stats['wait_sec']) instead of buffering unbounded audio.
  * drain() waits until every queued block is rendered (end of utterance / benchmark phase); close() stops the
    thread.
Latency: a WRITE's audio is complete when its last (flush_tail) block leaves the worker, i.e. up to one HiFT
call after the serial path would have finished it, while the Talker / Flow continue with the next WRITE.
`on_done(tag, t_submit, t_start, t_end, n_samples, tail)` (optional) is called from the worker after each block.
"""
import queue
import threading
import time


class AsyncHiFT:
    def __init__(self, inner, emit=None, max_pending=4, on_done=None, name='hift-async'):
        self.inner = inner
        self.emit = emit
        self.on_done = on_done
        self.scale = int(inner.scale)
        self.total_frames = 0
        self.total_samples = 0                  # promised (see module doc)
        self.tag = None                         # caller-set label carried to on_done (e.g. WRITE index)
        self.q = queue.Queue(maxsize=max(1, int(max_pending)))
        self.err = None
        self.stats = dict(blocks=0, wait_sec=0.0, max_queue=0)
        self._closed = False
        self.th = threading.Thread(target=self._run, name=name, daemon=True)
        self.th.start()

    # ------------------------------------------------------------------ caller side
    def _raise(self):
        if self.err is not None:
            e, self.err = self.err, None
            raise RuntimeError(f'async HiFT failed: {e!r}') from e

    def feed(self, new_mel, finalize=False, *, flush_tail=False):
        self._raise()
        if self._closed:
            raise RuntimeError('AsyncHiFT is closed')
        n = int(new_mel.size(-1))
        self.total_frames += n
        if finalize or flush_tail:
            self.total_samples = self.total_frames * self.scale
        item = (new_mel.detach().clone(), bool(finalize), bool(flush_tail), self.tag, time.perf_counter())
        t0 = time.perf_counter()
        self.q.put(item)
        self.stats['wait_sec'] += time.perf_counter() - t0
        self.stats['max_queue'] = max(self.stats['max_queue'], self.q.qsize())
        return new_mel.new_zeros((new_mel.size(0), 0))

    def drain(self):
        self.q.join()
        self._raise()

    def close(self):
        if not self._closed:
            self._closed = True
            self.q.put(None)
            self.th.join()
        self._raise()

    def __getattr__(self, name):                # other attributes: the wrapped stream (read after drain())
        if name in ('inner',) or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.inner, name)

    # ------------------------------------------------------------------ worker
    def _run(self):
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                if self.err is not None:        # after a failure: drop the rest, keep the first error
                    continue
                mel, fin, tail, tag, t_sub = item
                t_start = time.perf_counter()
                pcm = self.inner.feed(mel, finalize=fin, flush_tail=tail)
                t_end = time.perf_counter()
                if (fin or tail) and self.inner.total_samples != self.inner.total_frames * self.scale:
                    raise RuntimeError('HiFT tail did not render every committed mel frame '
                                       f'({self.inner.total_samples} != {self.inner.total_frames} x {self.scale})')
                self.stats['blocks'] += 1
                if self.emit is not None:
                    self.emit(pcm)
                if self.on_done is not None:
                    self.on_done(tag, t_sub, t_start, t_end, int(pcm.shape[-1]), fin or tail)
            except BaseException as e:          # noqa: BLE001  (re-raised in the caller's thread)
                self.err = e
            finally:
                self.q.task_done()
