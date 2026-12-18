import { Link, Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import HomePage from './pages/HomePage'
import LabsPage from './pages/LabsPage'
import ExplorePage from './pages/ExplorePage'
import QuizPage from './pages/QuizPage'

function NotFound() {
  return (
    <div className="not-found">
      <div className="eyebrow">404</div>
      <h1>这个页面不在学习地图上</h1>
      <p>可能是链接写错了。回到学习地图，从六个站点里挑一个继续。</p>
      <Link to="/" className="btn btn-primary btn-lg">
        回到学习地图
      </Link>
    </div>
  )
}

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<HomePage />} />
        <Route path="/labs" element={<Navigate to="/labs/preprocess" replace />} />
        <Route path="/labs/:chapter" element={<LabsPage />} />
        <Route path="/explore" element={<ExplorePage />} />
        <Route path="/quiz" element={<QuizPage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
