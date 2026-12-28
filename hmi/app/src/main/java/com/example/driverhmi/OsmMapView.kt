package com.example.driverhmi

import android.graphics.Color as AndroidColor
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import org.osmdroid.config.Configuration
import org.osmdroid.tileprovider.tilesource.TileSourceFactory
import org.osmdroid.util.BoundingBox
import org.osmdroid.util.GeoPoint
import org.osmdroid.views.CustomZoomButtonsController
import org.osmdroid.views.MapView
import org.osmdroid.views.overlay.Marker
import org.osmdroid.views.overlay.Polyline

@Composable
fun OsmMapView(
    lat: Double,
    lon: Double,
    destination: NavDestination?,
    route: RoutePreview?,
    navigating: Boolean,
    bearing: Float?,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    val mapView = remember {
        val osmCfg = Configuration.getInstance()
        val baseDir = File(context.cacheDir, "osmdroid").apply { mkdirs() }
        val tileDir = File(baseDir, "tiles").apply { mkdirs() }
        osmCfg.osmdroidBasePath = baseDir
        osmCfg.osmdroidTileCache = tileDir
        osmCfg.userAgentValue = "AMSC-AI-DriverHMI/1.0 (${context.packageName})"
        MapView(context).apply {
            setTileSource(TileSourceFactory.MAPNIK)
            setMultiTouchControls(true)
            zoomController.setVisibility(CustomZoomButtonsController.Visibility.NEVER)
            controller.setZoom(16.0)
            controller.setCenter(GeoPoint(lat, lon))
        }
    }

    DisposableEffect(lifecycleOwner, mapView) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> mapView.onResume()
                Lifecycle.Event.ON_PAUSE -> mapView.onPause()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        mapView.onResume()
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            mapView.onPause()
            mapView.onDetach()
        }
    }

    AndroidView(
        factory = { mapView },
        modifier = modifier.fillMaxSize(),
        update = { mv ->
            mv.overlays.clear()

            val carGeo = GeoPoint(lat, lon)

            // 1. OSRM 導航路線折線
            if (route != null && route.points.size >= 2) {
                val poly = Polyline(mv).apply {
                    setPoints(route.points.map { GeoPoint(it.latitude, it.longitude) })
                    outlinePaint.color = AndroidColor.parseColor("#1E88E5")
                    outlinePaint.strokeWidth = 14f
                }
                mv.overlays.add(poly)
            }

            // 2. 車輛目前位置標記
            val carMarker = Marker(mv).apply {
                position = carGeo
                setAnchor(Marker.ANCHOR_CENTER, Marker.ANCHOR_BOTTOM)
                title = "車輛位置"
            }
            mv.overlays.add(carMarker)

            // 3. 目的地標記
            val destLat = destination?.lat
            val destLon = destination?.lon
            if (destLat != null && destLon != null) {
                val destMarker = Marker(mv).apply {
                    position = GeoPoint(destLat, destLon)
                    setAnchor(Marker.ANCHOR_CENTER, Marker.ANCHOR_BOTTOM)
                    title = NavigationHelper.displayName(destination)
                }
                mv.overlays.add(destMarker)
            }

            // 4. 鏡頭模式：導航跟車 / 路線總覽 / 一般定位
            if (navigating) {
                mv.mapOrientation = -(bearing ?: 0f)
                mv.controller.setZoom(17.0)
                mv.controller.animateTo(carGeo)
            } else if (route != null && route.points.size >= 2) {
                mv.mapOrientation = 0f
                val lats = route.points.map { it.latitude }
                val lons = route.points.map { it.longitude }
                val box = BoundingBox(
                    lats.maxOrNull() ?: lat,
                    lons.maxOrNull() ?: lon,
                    lats.minOrNull() ?: lat,
                    lons.minOrNull() ?: lon
                )
                mv.post {
                    try {
                        mv.zoomToBoundingBox(box, true, 90)
                    } catch (_: Exception) {
                        mv.controller.animateTo(carGeo)
                    }
                }
            } else {
                mv.mapOrientation = 0f
                if (mv.zoomLevelDouble < 14.0) mv.controller.setZoom(16.0)
                mv.controller.animateTo(carGeo)
            }

            mv.invalidate()
        }
    )
}
