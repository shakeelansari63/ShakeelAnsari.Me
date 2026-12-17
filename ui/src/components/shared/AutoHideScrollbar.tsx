import { useEffect, useRef } from 'react';

const HIDE_DELAY = 2500;
const MIN_THUMB_HEIGHT = 32;
const EDGE_ZONE = 14;

export default function AutoHideScrollbar() {
  const rootRef = useRef<HTMLDivElement>(null);
  const thumbRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = rootRef.current;
    const thumb = thumbRef.current;
    if (!root || !thumb) return;

    let hideTimer: number | undefined;
    let scrollRafId = 0;
    let resizeRafId = 0;
    let hovering = false;
    let dragging = false;
    let dragPointerId = -1;
    let dragStartY = 0;
    let dragStartScrollTop = 0;
    let isVisible = false;
    let isScrollable = false;
    const metrics = { maxScroll: 0, maxThumbTop: 0 };

    const setVisible = (next: boolean) => {
      if (isVisible === next) return;
      isVisible = next;
      root.classList.toggle('is-visible', next);
    };

    const scheduleHide = () => {
      if (hideTimer !== undefined) window.clearTimeout(hideTimer);
      hideTimer = window.setTimeout(() => {
        hideTimer = undefined;
        if (!hovering && !dragging) setVisible(false);
      }, HIDE_DELAY);
    };

    const updateGeometry = () => {
      const doc = document.documentElement;
      const viewportHeight = window.innerHeight;
      const scrollHeight = doc.scrollHeight;

      isScrollable = scrollHeight > viewportHeight + 1;
      if (!isScrollable) {
        metrics.maxScroll = 0;
        metrics.maxThumbTop = 0;
        setVisible(false);
        return;
      }

      const thumbHeight = Math.max(
        MIN_THUMB_HEIGHT,
        Math.min(viewportHeight, (viewportHeight / scrollHeight) * viewportHeight)
      );
      const maxScroll = scrollHeight - viewportHeight;
      const maxThumbTop = viewportHeight - thumbHeight;
      const scrollTop = Math.min(Math.max(window.scrollY, 0), maxScroll);
      const thumbTop = maxScroll > 0 ? (scrollTop / maxScroll) * maxThumbTop : 0;

      metrics.maxScroll = maxScroll;
      metrics.maxThumbTop = maxThumbTop;

      thumb.style.height = `${thumbHeight}px`;
      thumb.style.transform = `translateY(${thumbTop}px)`;
    };

    const onScroll = () => {
      if (scrollRafId) return;
      scrollRafId = window.requestAnimationFrame(() => {
        scrollRafId = 0;
        updateGeometry();
        if (!isScrollable) return;
        setVisible(true);
        scheduleHide();
      });
    };

    const onResize = () => {
      if (resizeRafId) return;
      resizeRafId = window.requestAnimationFrame(() => {
        resizeRafId = 0;
        updateGeometry();
      });
    };

    const stopHover = () => {
      if (!hovering || dragging) return;
      hovering = false;
      root.classList.remove('is-hovered');
      scheduleHide();
    };

    const onPointerMove = (event: PointerEvent) => {
      if (event.pointerType !== 'mouse' || dragging) return;

      const nearEdge = event.clientX >= window.innerWidth - EDGE_ZONE;
      if (nearEdge) {
        if (!hovering) {
          hovering = true;
          root.classList.add('is-hovered');
          if (hideTimer !== undefined) {
            window.clearTimeout(hideTimer);
            hideTimer = undefined;
          }
          updateGeometry();
        }
        if (isScrollable) setVisible(true);
      } else {
        stopHover();
      }
    };

    const onThumbPointerDown = (event: PointerEvent) => {
      if (event.pointerType !== 'mouse' || event.button !== 0) return;
      updateGeometry();
      if (!isScrollable) return;

      event.preventDefault();
      event.stopPropagation();

      dragging = true;
      dragPointerId = event.pointerId;
      dragStartY = event.clientY;
      dragStartScrollTop = window.scrollY;
      root.classList.add('is-dragging');

      if (hideTimer !== undefined) {
        window.clearTimeout(hideTimer);
        hideTimer = undefined;
      }
      setVisible(true);

      try {
        thumb.setPointerCapture(event.pointerId);
      } catch {
        // Pointer capture is best-effort; dragging still works while over the thumb.
      }
    };

    const onThumbPointerMove = (event: PointerEvent) => {
      if (!dragging || event.pointerId !== dragPointerId) return;

      event.preventDefault();
      if (metrics.maxScroll <= 0 || metrics.maxThumbTop <= 0) return;

      const deltaY = event.clientY - dragStartY;
      const nextScrollTop = Math.min(
        Math.max(dragStartScrollTop + (deltaY / metrics.maxThumbTop) * metrics.maxScroll, 0),
        metrics.maxScroll
      );
      window.scrollTo(0, nextScrollTop);
      updateGeometry();
      setVisible(true);
    };

    const finishDrag = (event: PointerEvent) => {
      if (!dragging || event.pointerId !== dragPointerId) return;

      dragging = false;
      dragPointerId = -1;
      root.classList.remove('is-dragging');

      try {
        if (thumb.hasPointerCapture(event.pointerId)) {
          thumb.releasePointerCapture(event.pointerId);
        }
      } catch {
        // Ignore capture release errors.
      }

      hovering = event.pointerType === 'mouse' && event.clientX >= window.innerWidth - EDGE_ZONE;
      root.classList.toggle('is-hovered', hovering);
      if (hovering) {
        if (hideTimer !== undefined) {
          window.clearTimeout(hideTimer);
          hideTimer = undefined;
        }
      } else {
        scheduleHide();
      }
    };

    updateGeometry();

    thumb.addEventListener('pointerdown', onThumbPointerDown);
    thumb.addEventListener('pointermove', onThumbPointerMove);
    thumb.addEventListener('pointerup', finishDrag);
    thumb.addEventListener('pointercancel', finishDrag);
    thumb.addEventListener('lostpointercapture', finishDrag);

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onResize);
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('blur', stopHover);
    document.addEventListener('mouseleave', stopHover);

    const resizeObserver = new ResizeObserver(() => updateGeometry());
    resizeObserver.observe(document.body);

    return () => {
      if (scrollRafId) window.cancelAnimationFrame(scrollRafId);
      if (resizeRafId) window.cancelAnimationFrame(resizeRafId);
      if (hideTimer !== undefined) window.clearTimeout(hideTimer);
      resizeObserver.disconnect();
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('blur', stopHover);
      document.removeEventListener('mouseleave', stopHover);
      thumb.removeEventListener('pointerdown', onThumbPointerDown);
      thumb.removeEventListener('pointermove', onThumbPointerMove);
      thumb.removeEventListener('pointerup', finishDrag);
      thumb.removeEventListener('pointercancel', finishDrag);
      thumb.removeEventListener('lostpointercapture', finishDrag);
      root.classList.remove('is-visible', 'is-hovered', 'is-dragging');
    };
  }, []);

  return (
    <div ref={rootRef} className="auto-scrollbar" aria-hidden="true">
      <div ref={thumbRef} className="auto-scrollbar-thumb" />
    </div>
  );
}
