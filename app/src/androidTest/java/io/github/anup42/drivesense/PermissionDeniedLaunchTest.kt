package io.github.anup42.drivesense

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.espresso.Espresso.onView
import androidx.test.espresso.assertion.ViewAssertions.matches
import androidx.test.espresso.matcher.ViewMatchers.isDisplayed
import androidx.test.espresso.matcher.ViewMatchers.withId
import androidx.test.espresso.matcher.ViewMatchers.withText
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.By
import androidx.test.uiautomator.UiDevice
import androidx.test.uiautomator.Until
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class PermissionDeniedLaunchTest {
    @Test
    fun launchWithDeniedCameraPermissionShowsReadableState() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        assertEquals(
            "The smoke test requires a fresh emulator with camera permission denied",
            PackageManager.PERMISSION_DENIED,
            context.checkSelfPermission(Manifest.permission.CAMERA)
        )
        context.getSharedPreferences("drivesense_settings", Context.MODE_PRIVATE)
            .edit()
            .putBoolean("require_driving_check", false)
            .commit()

        ActivityScenario.launch(MainActivity::class.java).use {
            val device = UiDevice.getInstance(InstrumentationRegistry.getInstrumentation())
            val denyButton = device.wait(
                Until.findObject(By.res("com.android.permissioncontroller", "permission_deny_button")),
                5_000L
            ) ?: device.findObject(By.textContains("Don’t allow"))
                ?: device.findObject(By.textContains("Don't allow"))
            denyButton?.click()

            onView(withId(R.id.statusText))
                .check(matches(isDisplayed()))
                .check(matches(withText(R.string.status_permission_denied)))
        }
    }
}
