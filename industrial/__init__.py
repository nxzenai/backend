"""NxZenAI Industrial Suite, integrated into the main NxZenAI backend.

Layout:
    industrial/suite/   the validated Industrial Suite code (products, platform_security, portal,
                        shared), vendored unchanged from the standalone reference repository
                        NxZenAI_Industrial_Suite; see industrial/README.md
    industrial/server/  the reference unified-backend wrapper (routers, gateway dispatch, in-process
                        product host) with integrated-mode wiring and the NxZenAI identity adapter
    industrial/runtime  lifecycle used by app/lifespan.py

Persistence: MongoDB database INDUSTRIAL_DB (default industrial_suite) on the same cluster as
ai_studio_db, through a separate PyMongo client built from the main backend's MONGODB_URI.
"""
