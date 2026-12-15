"use client";

import { useState } from 'react';
import { useRouter, usePathname } from 'next/navigation';
import { Layout, Menu, Button, Drawer, Space } from 'antd';
import {
  HomeOutlined,
  StarOutlined,
  BookOutlined,
  ReadOutlined,
  BarChartOutlined,
  CalendarOutlined,
  FolderOutlined,
  SunOutlined,
  MoonOutlined,
  MenuOutlined,
  CloseOutlined,
} from '@ant-design/icons';
import { userData } from '../../data/profile';
import { settings } from '../../data/settings';
import { useTheme } from '../../context/ThemeContext';
import styles from './ToolBar.module.scss';

const { Header } = Layout;

export default function ToolBar() {
  const router = useRouter();
  const pathname = usePathname() ?? "/";
  const [menuOpen, setMenuOpen] = useState(false);
  const { theme, toggleTheme } = useTheme();

  const scrollTo = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' });
    }
  };

  const statsNav = (id: string) => {
    setMenuOpen(false);
    if (pathname !== '/stats') {
      router.push('/stats');
      setTimeout(() => scrollTo(id), 300);
    } else {
      scrollTo(id);
    }
  };

  const menuItems = [
    ...(settings.showExpo
      ? [
          {
            key: 'expo',
            label: 'Expo',
            icon: <StarOutlined />,
            visible: !pathname.startsWith('/expo'),
            action: () => {
              setMenuOpen(false);
              router.push('/expo');
            },
          },
        ]
      : []),
    ...(settings.showBlogs
      ? [
          {
            key: 'blogs',
            label: 'Blogs',
            icon: <BookOutlined />,
            visible: !pathname.startsWith('/blog'),
            action: () => {
              setMenuOpen(false);
              router.push('/blog');
            },
          },
        ]
      : []),
    ...(settings.showTutorial
      ? [
          {
            key: 'learn',
            label: 'Learn',
            icon: <ReadOutlined />,
            visible: !pathname.startsWith('/learn'),
            action: () => {
              setMenuOpen(false);
              router.push('/learn');
            },
          },
        ]
      : []),
    {
      key: 'stats',
      label: 'Stats',
      icon: <BarChartOutlined />,
      visible: !pathname.startsWith('/stats'),
      action: () => {
        setMenuOpen(false);
        router.push('/stats');
      },
    },
    {
      key: 'contributions',
      label: 'Contributions',
      icon: <CalendarOutlined />,
      visible: pathname === '/stats',
      action: () => statsNav('contributions'),
    },
    {
      key: 'projects',
      label: 'Projects',
      icon: <FolderOutlined />,
      visible: pathname === '/stats',
      action: () => statsNav('projects'),
    },
  ];

  const visibleMenuItems = menuItems.filter(item => item.visible);

  const handleMenuClick = (key: string) => {
    const item = visibleMenuItems.find(m => m.key === key);
    if (item) item.action();
  };

  const startContent = pathname === '/' || pathname === '/stats' ? (
    <span
      className={styles.brand}
      onClick={() => router.push('/')}
    >
      @{userData.devUsername}
    </span>
  ) : (
    <Button type="text" icon={<HomeOutlined />} onClick={() => router.push('/')}>
      Home
    </Button>
  );

  const navItems = (
    <Space className={styles.navGroup} size="small">
      {settings.showExpo && !pathname.startsWith('/expo') && (
        <Button type="text" icon={<StarOutlined />} onClick={() => router.push('/expo')}>
          Expo
        </Button>
      )}
      {settings.showBlogs && !pathname.startsWith('/blog') && (
        <Button type="text" icon={<BookOutlined />} onClick={() => router.push('/blog')}>
          Blogs
        </Button>
      )}
      {settings.showTutorial && !pathname.startsWith('/learn') && (
        <Button type="text" icon={<ReadOutlined />} onClick={() => router.push('/learn')}>
          Learn
        </Button>
      )}
      {!pathname.startsWith('/stats') && (
        <Button type="text" icon={<BarChartOutlined />} onClick={() => router.push('/stats')}>
          Stats
        </Button>
      )}
      {pathname === '/stats' && (
        <>
          <Button type="text" icon={<CalendarOutlined />} onClick={() => statsNav('contributions')}>
            Contributions
          </Button>
          <Button type="text" icon={<FolderOutlined />} onClick={() => statsNav('projects')}>
            Projects
          </Button>
        </>
      )}
    </Space>
  );

  const themeToggle = (
    <Button
      type="text"
      icon={theme === 'light' ? <MoonOutlined /> : <SunOutlined />}
      onClick={toggleTheme}
      aria-label={theme === 'light' ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
      className={styles.themeToggle}
    />
  );

  const mobileMenuButton = (
    <Button
      type="text"
      icon={menuOpen ? <CloseOutlined /> : <MenuOutlined />}
      onClick={() => setMenuOpen(open => !open)}
      aria-label={menuOpen ? 'Close menu' : 'Open menu'}
      className={styles.mobileMenuBtn}
    />
  );

  return (
    <>
      <Drawer
        title="Navigation"
        placement="right"
        open={menuOpen}
        onClose={() => setMenuOpen(false)}
        width={240}
        styles={{
          header: { borderBottom: 'none', padding: '16px 20px' },
          body: { padding: '8px 16px' },
        }}
        className={styles.drawer}
      >
        <Menu
          mode="inline"
          selectable
          onClick={({ key }) => handleMenuClick(key)}
          style={{ borderRight: 'none' }}
          items={visibleMenuItems.map(item => ({
            key: item.key,
            label: item.label,
            icon: item.icon,
          }))}
        />
      </Drawer>
      <Header className={styles.header}>
        <div className={styles.headerInner}>
          <div className={styles.start}>{startContent}</div>
          <div className={styles.end}>
            {navItems}
            {themeToggle}
            {mobileMenuButton}
          </div>
        </div>
      </Header>
    </>
  );
}
