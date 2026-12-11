import React from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  Brain,
  CheckCircle2,
  Cpu,
  Database,
  GitBranch,
  Layers,
  ShieldCheck,
  Sparkles,
  Stethoscope,
} from 'lucide-react';
import { ThreeDHeroCanvas } from '@/visualization/ThreeDHeroCanvas';
import { useAuth } from '@/context/AuthContext';

const WORKFLOW_STEPS = [
  { step: '01', title: 'Upload & De-Identify', desc: 'Ingest PNG/JPEG/ZIP/DICOM scans with SHA-256 deduplication and patient-level train/val/test split.' },
  { step: '02', title: 'Initial Seed (20%)', desc: 'Sample initial 20% strictly from the eligible training pool—never from held-out validation or test splits.' },
  { step: '03', title: 'Doctor Verification', desc: 'Radiologists verify initial ground truth inside the clinical viewer with brightness, contrast & pan controls.' },
  { step: '04', title: 'Train & Committee', desc: 'Train PyTorch ResNet/EfficientNet backbones + a 3-model QBC ensemble with class imbalance weighting.' },
  { step: '05', title: 'Multi-Strategy Query', desc: 'Score remaining unlabeled pool via Hybrid acquisition: α·Uncertainty + β·Diversity + γ·Committee Disagreement.' },
  { step: '06', title: 'Human Feedback & Retrain', desc: 'Doctors accept, correct, or reject provisional AI labels; verified samples expand training into V2, V3…' },
];

export function LandingPage() {
  const { user } = useAuth();

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-navy-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-medical-500 to-teal-500 text-white shadow">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <span className="text-base font-bold tracking-tight text-white">MedAL Studio</span>
              <span className="block text-[11px] text-teal-400">Adaptive Active Learning Imaging</span>
            </div>
          </div>
          <nav className="flex items-center gap-3">
            {user ? (
              <Link
                to={user.role === 'doctor' ? '/doctor' : '/admin'}
                className="inline-flex items-center gap-2 rounded-lg bg-medical-600 px-4 py-2 text-xs font-semibold text-white hover:bg-medical-500"
              >
                Open Workspace <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            ) : (
              <>
                <Link
                  to="/login"
                  className="rounded-lg border border-slate-700 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-navy-800"
                >
                  Sign In
                </Link>
                <Link
                  to="/register"
                  className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-medical-500 to-teal-500 px-4 py-2 text-xs font-semibold text-white hover:opacity-95"
                >
                  Get Started <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </>
            )}
          </nav>
        </div>
      </header>

      {/* Hero Section with Medical Background + 3D Interactive Scene */}
      <section className="relative overflow-hidden border-b border-slate-800/80">
        <div
          className="absolute inset-0 bg-cover bg-center opacity-15"
          style={{ backgroundImage: "url('/assets/medical/chest_xray_normal_1.png')" }}
        />
        <div className="absolute inset-0 bg-gradient-to-b from-navy-950/90 via-navy-950/85 to-navy-950" />

        <div className="relative mx-auto grid max-w-7xl items-center gap-10 px-4 py-14 sm:px-6 lg:grid-cols-12 lg:py-20">
          <div className="lg:col-span-6 space-y-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-teal-500/30 bg-teal-500/10 px-3 py-1 text-xs font-medium text-teal-300">
              <Sparkles className="h-3.5 w-3.5" />
              IEEE Research Framework · Human-in-the-Loop Medical AI
            </div>
            <h1 className="text-3xl font-bold tracking-tight text-white sm:text-5xl leading-tight">
              Cost-Efficient Medical Image Annotation via{' '}
              <span className="bg-gradient-to-r from-sky-400 to-teal-400 bg-clip-text text-transparent">
                Multi-Strategy Active Learning
              </span>
            </h1>
            <p className="text-sm leading-relaxed text-slate-300 sm:text-base">
              MedAL Studio unites <strong>Uncertainty Sampling</strong>,{' '}
              <strong>Core-Set Diversity</strong>, and <strong>Query-by-Committee</strong> inside a
              transparent doctor verification workspace. Instead of annotating 100% of thousands of
              X-rays, CT, and MRI scans manually, clinicians prioritize the highest-value diagnostic
              cases while provisional AI predictions remain strictly separated from verified labels.
            </p>
            <div className="flex flex-wrap gap-3">
              <Link
                to={user ? '/admin' : '/login'}
                className="inline-flex items-center gap-2 rounded-xl bg-medical-600 px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-medical-600/20 hover:bg-medical-500"
              >
                Launch Annotation Platform <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to="/register"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-navy-900/80 px-5 py-3 text-sm font-medium text-slate-200 hover:bg-navy-800"
              >
                Create Researcher / Doctor Account
              </Link>
            </div>
            <div className="grid grid-cols-3 gap-4 border-t border-slate-800 pt-5 text-xs">
              <div>
                <p className="font-mono text-lg font-bold text-sky-400">4 Strategies</p>
                <p className="text-slate-400">Uncertainty · Diversity · QBC · Hybrid</p>
              </div>
              <div>
                <p className="font-mono text-lg font-bold text-teal-400">Leakage-Safe</p>
                <p className="text-slate-400">Patient-grouped Train / Val / Test</p>
              </div>
              <div>
                <p className="font-mono text-lg font-bold text-emerald-400">INR Analytics</p>
                <p className="text-slate-400">Measured time & ablation benchmarks</p>
              </div>
            </div>
          </div>

          <div className="h-[360px] sm:h-[420px] lg:col-span-6">
            <ThreeDHeroCanvas />
          </div>
        </div>
      </section>

      {/* Medical Modality Showcase */}
      <section className="mx-auto max-w-7xl px-4 py-14 sm:px-6">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-teal-400">
              Multi-Modality Medical Imaging
            </p>
            <h2 className="mt-1 text-2xl font-bold text-white">
              Built for Thoracic X-Ray, Brain MRI & Multi-Organ CT Workflows
            </h2>
          </div>
          <p className="text-xs text-slate-400">
            All sample scans below are locally bundled, de-identified open-licensed research imagery.
          </p>
        </div>

        <div className="grid gap-5 md:grid-cols-3">
          {[
            {
              img: '/assets/medical/chest_xray_pneumonia_1.png',
              title: 'Thoracic Radiographs (X-Ray)',
              desc: 'De-identified chest radiographs with Grad-CAM gradient saliency overlays and class-imbalance weighted training.',
              tag: 'ResNet18 / EfficientNet',
            },
            {
              img: '/assets/medical/brain_mri_slice_3.png',
              title: 'Neuroimaging Phantom & MRI',
              desc: 'Supports grayscale inversion, contrast windowing, and region-of-interest proposals for subtle lesions.',
              tag: 'DICOM De-Identification',
            },
            {
              img: '/assets/medical/ct_liver_slice.png',
              title: 'Abdominal CT Slices',
              desc: 'Penultimate layer embeddings indexed via FAISS Core-Set k-Center greedy selection for wide feature coverage.',
              tag: 'FAISS Core-Set + QBC',
            },
          ].map((card) => (
            <div
              key={card.title}
              className="group overflow-hidden rounded-xl border border-slate-800 bg-navy-900/70 transition hover:border-sky-500/40"
            >
              <div className="relative h-44 overflow-hidden bg-black">
                <img
                  src={card.img}
                  alt={card.title}
                  className="h-full w-full object-cover opacity-85 transition duration-300 group-hover:scale-105"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-navy-950 via-transparent to-transparent" />
                <span className="absolute bottom-2.5 left-3 rounded-md bg-navy-950/80 px-2 py-0.5 font-mono text-[10px] text-teal-300">
                  {card.tag}
                </span>
              </div>
              <div className="p-4">
                <h3 className="text-sm font-semibold text-white">{card.title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{card.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Active Learning Core Pillars */}
      <section className="border-y border-slate-800/80 bg-navy-900/40 py-14">
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <div className="mb-10 max-w-2xl">
            <p className="text-xs font-semibold uppercase tracking-wider text-sky-400">
              Research Methodology (IEEE.pdf)
            </p>
            <h2 className="mt-1 text-2xl font-bold text-white">
              Four Mathematical Acquisition Pillars + Modular Research Extensions
            </h2>
          </div>

          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {[
              {
                icon: <Brain className="h-5 w-5 text-sky-400" />,
                title: 'Uncertainty Sampling',
                formula: 'H(x) = -Σ p(c|x) log p(c|x) / log C',
                desc: 'Least Confidence, Margin Sampling, Normalized Shannon Entropy, and optional MC Dropout BALD.',
              },
              {
                icon: <Layers className="h-5 w-5 text-teal-400" />,
                title: 'Diversity (Core-Set)',
                formula: 'argmax_U min_L d(φ(x_i), φ(x_j))',
                desc: 'FAISS K-Center Greedy over penultimate feature embeddings with batch-aware redundancy prevention.',
              },
              {
                icon: <GitBranch className="h-5 w-5 text-emerald-400" />,
                title: 'Query-by-Committee',
                formula: '(1/|C|) Σ D_KL(P_m || P̄)',
                desc: 'Multi-model committee disagreement via Vote Entropy, KL Divergence, and Jensen-Shannon Divergence.',
              },
              {
                icon: <Cpu className="h-5 w-5 text-amber-400" />,
                title: 'Hybrid Acquisition',
                formula: 'H(x) = αU(x) + βD(x) + γQ(x)',
                desc: 'Percentile-rank normalized fusion (default 0.40 / 0.30 / 0.30) with explainable selection reasons.',
              },
            ].map((item) => (
              <div key={item.title} className="rounded-xl border border-slate-800 bg-navy-950 p-5">
                <div className="mb-3 inline-flex rounded-lg bg-navy-900 p-2.5">{item.icon}</div>
                <h3 className="text-sm font-semibold text-white">{item.title}</h3>
                <p className="mt-1 font-mono text-[11px] text-teal-300">{item.formula}</p>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Iterative Workflow */}
      <section className="mx-auto max-w-7xl px-4 py-14 sm:px-6">
        <div className="mb-8">
          <p className="text-xs font-semibold uppercase tracking-wider text-teal-400">
            End-to-End Pipeline
          </p>
          <h2 className="mt-1 text-2xl font-bold text-white">Iterative Active Learning Loop</h2>
        </div>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {WORKFLOW_STEPS.map((w) => (
            <div key={w.step} className="rounded-xl border border-slate-800 bg-navy-900/60 p-5">
              <span className="font-mono text-xs font-bold text-sky-400">STEP {w.step}</span>
              <h3 className="mt-1 text-sm font-semibold text-white">{w.title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{w.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Footer & Research Compliance Notice */}
      <footer className="border-t border-slate-800 bg-navy-950 py-8">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 text-xs text-slate-400 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-teal-400" />
            <span>
              MedAL Studio is a medical imaging research and annotation platform, not an independently validated clinical diagnosis tool.
            </span>
          </div>
          <div className="flex items-center gap-4">
            <span className="inline-flex items-center gap-1">
              <Database className="h-3.5 w-3.5" /> PostgreSQL + PyTorch + MONAI + FAISS
            </span>
            <span className="inline-flex items-center gap-1">
              <Stethoscope className="h-3.5 w-3.5" /> Transparent Human Verification
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
