"use client";

import { Row, Col } from 'antd';
import ToolBar from '../components/shared/ToolBar';
import PageFooter from '../components/shared/PageFooter';
import ExpoCard from '../components/Expo/ExpoCard';
import { userData } from '../data/profile';

export default function ExpoPage() {
  return (
    <>
      <ToolBar />
      <div className="app-container">
        <h1 className="text-3xl font-bold mb-6" style={{ color: 'var(--ant-color-text)' }}>Expo</h1>
        <Row gutter={[16, 16]}>
          {userData.expo.map(item => (
            <Col key={item.name} xs={24} md={12}>
              <ExpoCard item={item} />
            </Col>
          ))}
        </Row>
        <PageFooter />
      </div>
    </>
  );
}
