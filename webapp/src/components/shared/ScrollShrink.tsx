"use client";

import { useEffect } from 'react';

const SCROLL_THRESHOLD = 80;
const SCROLLBAR_FADE_MS = 800;
const SCROLLBAR_HOVER_ZONE = 24;

export default function ScrollShrink() {
  useEffect(() => {
    const root = document.documentElement;
    const body = document.body;
    let hideTimer: ReturnType<typeof setTimeout> | undefined;
    let hoveringScrollbar = false;

    const toggleBoth = (name: string, active: boolean) => {
      root.classList.toggle(name, active);
      body.classList.toggle(name, active);
    };

    const setScrollbarHover = (next: boolean) => {
      if (next === hoveringScrollbar) return;
      hoveringScrollbar = next;
      toggleBoth('scrollbar-hover', next);
    };

    const updateScrolled = () => {
      root.classList.toggle('scrolled', window.scrollY > SCROLL_THRESHOLD);
    };

    const onScroll = () => {
      updateScrolled();
      toggleBoth('scrolling', true);
      window.clearTimeout(hideTimer);
      hideTimer = setTimeout(() => toggleBoth('scrolling', false), SCROLLBAR_FADE_MS);
    };

    const onPointerMove = (event: PointerEvent) => {
      setScrollbarHover(
        window.innerWidth - event.clientX <= SCROLLBAR_HOVER_ZONE,
      );
    };

    const onPointerLeave = () => setScrollbarHover(false);

    updateScrolled();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    root.addEventListener('pointerleave', onPointerLeave);
    window.addEventListener('blur', onPointerLeave);

    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointerMove);
      root.removeEventListener('pointerleave', onPointerLeave);
      window.removeEventListener('blur', onPointerLeave);
      window.clearTimeout(hideTimer);
      root.classList.remove('scrolling', 'scrollbar-hover');
      body.classList.remove('scrolling', 'scrollbar-hover');
    };
  }, []);

  return null;
}
