"use client";

import { useState } from 'react';
import { Skeleton } from 'antd';
import { PictureOutlined } from '@ant-design/icons';

interface Props {
  src: string;
  alt?: string;
  maxWidth?: number;
  maxHeight?: number;
  aspectRatio?: string;
  rounded?: boolean;
  className?: string;
}

export default function LazyImage({
  src,
  alt,
  maxWidth,
  maxHeight,
  aspectRatio = '2 / 1',
  rounded = false,
  className = '',
}: Props) {
  const [loaded, setLoaded] = useState(false);

  // An empty src makes the browser re-request the current page and triggers a
  // React warning. Render nothing until a real URL is available (e.g. while the
  // GitHub profile is still loading on the homepage).
  if (!src) return null;

  const borderRadius = rounded ? '50%' : '8px';

  return (
    <div
      className={`flex justify-center my-3 ${className}`}
      style={{
        position: 'relative',
        ...(maxWidth !== undefined && { maxWidth: `${maxWidth}px` }),
        marginLeft: 'auto',
        marginRight: 'auto',
      }}
    >
      {!loaded && (
        <Skeleton.Node
          active
          style={{
            width: '100%',
            aspectRatio,
            borderRadius,
          }}
        >
          <PictureOutlined style={{ fontSize: 32, opacity: 0.45 }} />
        </Skeleton.Node>
      )}
      <div
        style={{
          position: 'relative',
          maxWidth: '100%',
          ...(maxHeight !== undefined && { maxHeight: `${maxHeight}px` }),
          overflow: 'hidden',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          borderRadius,
        }}
      >
        <img
          src={src}
          alt={alt}
          loading="lazy"
          onLoad={() => setLoaded(true)}
          className={loaded ? 'image-entrance' : ''}
          style={{
            maxWidth: '100%',
            ...(maxHeight !== undefined && { maxHeight: `${maxHeight}px` }),
            width: 'auto',
            height: 'auto',
            display: 'block',
            opacity: loaded ? 1 : 0,
          }}
        />
      </div>
    </div>
  );
}