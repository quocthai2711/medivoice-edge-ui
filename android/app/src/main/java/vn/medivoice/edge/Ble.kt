package vn.medivoice.edge

import android.annotation.SuppressLint
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothGattDescriptor
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.os.Build
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * Sức khỏe's Bluetooth: a blood-pressure cuff, heart-rate strap or pulse oximeter that speaks
 * the standard Bluetooth health profiles. The laptop does this with bleak (src/health/ble.py);
 * here Android's BLE stack scans, connects and turns on notifications / indications, and every
 * packet goes to Python (mv_bridge.ble_data), where the laptop's src/health/gatt.py decodes it.
 * Permissions (Nearby devices) are asked the first time the user scans.
 */
@SuppressLint("MissingPermission") // every entry point checks [ensurePermission] first
class Ble(private val context: Context) {

    /** A packet from the connected device: address, characteristic UUID, raw value. */
    var onData: ((String, String, ByteArray) -> Unit)? = null

    /** Asks the user for the Bluetooth permissions (MainActivity); true when granted. */
    @Volatile var ensurePermission: (() -> Boolean)? = null

    private val manager = context.getSystemService(BluetoothManager::class.java)
    @Volatile private var gatt: BluetoothGatt? = null

    fun available(): Boolean = manager?.adapter?.isEnabled == true

    fun scan(timeoutS: Double): JSONObject {
        val adapter = manager?.adapter
        if (adapter == null || !adapter.isEnabled) return fail("Bluetooth đang tắt: bật Bluetooth trong Cài đặt của máy rồi thử lại.")
        if (ensurePermission?.invoke() != true) return fail("Chưa được phép dùng Bluetooth (Thiết bị lân cận). Cho phép trong hộp thoại rồi quét lại.")
        val scanner = adapter.bluetoothLeScanner ?: return fail("Máy này không quét được Bluetooth LE.")
        val found = LinkedHashMap<String, JSONObject>()
        val cb = object : ScanCallback() {
            override fun onScanResult(callbackType: Int, r: ScanResult) {
                val uuids = JSONArray()
                r.scanRecord?.serviceUuids?.forEach { uuids.put(it.uuid.toString()) }
                val name = r.scanRecord?.deviceName ?: try { r.device.name } catch (_: SecurityException) { null }
                synchronized(found) {
                    found[r.device.address] = JSONObject().put("address", r.device.address)
                        .put("name", name ?: JSONObject.NULL).put("rssi", r.rssi).put("uuids", uuids)
                }
            }

            override fun onScanFailed(errorCode: Int) {
                Log.w(TAG, "BLE scan failed: $errorCode")
            }
        }
        return try {
            scanner.startScan(null, ScanSettings.Builder().setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY).build(), cb)
            Thread.sleep((timeoutS.coerceIn(1.0, 20.0) * 1000).toLong())
            scanner.stopScan(cb)
            JSONObject().put("ok", true).put("devices", JSONArray(synchronized(found) { found.values.toList() }))
        } catch (e: Exception) {
            Log.e(TAG, "BLE scan", e)
            fail("Không quét được Bluetooth.", e.message)
        }
    }

    /** Connect and subscribe to every characteristic in [wanted] (UUIDs that gatt.py decodes). */
    fun connect(address: String, wanted: Set<String>): JSONObject {
        val adapter = manager?.adapter
        if (adapter == null || !adapter.isEnabled) return fail("Máy này không có Bluetooth hoặc Bluetooth đang tắt.")
        if (ensurePermission?.invoke() != true) return fail("Chưa được phép dùng Bluetooth (Thiết bị lân cận).")
        disconnect()
        val device = try { adapter.getRemoteDevice(address) } catch (e: IllegalArgumentException) { return fail("Địa chỉ thiết bị không hợp lệ.") }
        val ready = CountDownLatch(1)
        var discovered = false
        val writes = java.util.concurrent.LinkedBlockingQueue<Int>()
        val cb = object : BluetoothGattCallback() {
            override fun onConnectionStateChange(g: BluetoothGatt, status: Int, newState: Int) {
                if (newState == BluetoothProfile.STATE_CONNECTED) {
                    g.discoverServices()
                } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                    if (gatt === g) gatt = null
                    g.close()
                    ready.countDown()
                }
            }

            override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
                discovered = status == BluetoothGatt.GATT_SUCCESS
                ready.countDown()
            }

            override fun onDescriptorWrite(g: BluetoothGatt, d: BluetoothGattDescriptor, status: Int) {
                writes.offer(status)
            }

            override fun onCharacteristicChanged(g: BluetoothGatt, c: BluetoothGattCharacteristic, value: ByteArray) {
                onData?.invoke(address, c.uuid.toString(), value)
            }

            @Deprecated("Deprecated in Java")
            override fun onCharacteristicChanged(g: BluetoothGatt, c: BluetoothGattCharacteristic) {
                if (Build.VERSION.SDK_INT < 33) @Suppress("DEPRECATION") onData?.invoke(address, c.uuid.toString(), c.value ?: ByteArray(0))
            }
        }
        val g = device.connectGatt(context, false, cb, BluetoothDevice.TRANSPORT_LE)
        gatt = g
        if (!ready.await(20, TimeUnit.SECONDS) || !discovered) {
            disconnect()
            return fail("Không kết nối được thiết bị. Bật thiết bị, để gần máy và thử lại.", "no services")
        }
        val subscribed = JSONArray()
        for (service in g.services) {
            for (c in service.characteristics) {
                val uuid = c.uuid.toString().lowercase()
                if (uuid !in wanted) continue
                val indicate = c.properties and BluetoothGattCharacteristic.PROPERTY_INDICATE != 0
                val notify = c.properties and BluetoothGattCharacteristic.PROPERTY_NOTIFY != 0
                if (!indicate && !notify) continue
                val cccd = c.getDescriptor(CCCD) ?: continue
                g.setCharacteristicNotification(c, true)
                val value = if (indicate) BluetoothGattDescriptor.ENABLE_INDICATION_VALUE else BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
                val started = if (Build.VERSION.SDK_INT >= 33) {
                    g.writeDescriptor(cccd, value) == BluetoothGatt.GATT_SUCCESS
                } else {
                    @Suppress("DEPRECATION")
                    cccd.value = value
                    @Suppress("DEPRECATION") g.writeDescriptor(cccd)
                }
                // One descriptor write at a time: wait for its callback before the next.
                if (started && writes.poll(5, TimeUnit.SECONDS) == BluetoothGatt.GATT_SUCCESS) subscribed.put(service.uuid.toString())
            }
        }
        if (subscribed.length() == 0) {
            disconnect()
            return fail("Thiết bị này không dùng chuẩn Bluetooth y tế (nhịp tim / huyết áp / SpO2) nên chưa đọc được.")
        }
        return JSONObject().put("ok", true).put("subscribed", subscribed)
    }

    fun disconnect() {
        val g = gatt ?: return
        gatt = null
        try {
            g.disconnect()
            g.close()
        } catch (_: Exception) {
        }
    }

    private fun fail(message: String, detail: String? = null) =
        JSONObject().put("ok", false).put("message", message).put("detail", detail ?: "")

    companion object {
        private const val TAG = "MediVoice"
        private val CCCD: UUID = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")
    }
}
