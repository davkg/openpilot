import struct

import usb1

import openpilot.cereal.messaging as messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.hardware.usb import CHESTNUT_USB_PRODUCT, get_usb_state, is_chestnut_usb_id


def read_chestnut_state(handle, gpu_state=None):
  msg = messaging.new_message('chestnutState')
  if gpu_state is not None:
    msg.chestnutState = gpu_state
  state = msg.chestnutState
  try:
    raw = handle.controlRead(0xC0, 0xC0, 0, 0, 5, timeout=100)
    state.supplyVoltage, state.supplyCurrent, state.supplyFault = struct.unpack('<Hh?', bytes(raw))
    raw = handle.controlRead(0xC0, 0xE4, 0xB450, 0, 1, timeout=100)
    state.pcieLtssm, = struct.unpack('B', bytes(raw))
    msg.valid = True
  except (usb1.USBError, struct.error):
    msg.valid = False
  return msg


def chestnut_state_thread(end_event):
  pm = messaging.PubMaster(['chestnutState'])
  sm = messaging.SubMaster(['chestnutGpuState'])
  while not end_event.is_set():
    devices = [d for d in get_usb_state() if is_chestnut_usb_id(d['vendorId'], d['productId']) and
               d['product'] == CHESTNUT_USB_PRODUCT]
    if len(devices) == 1:
      # a libusb context doesn't pick up a device that appears after it was made (since AGNOS 20), so open on a new one
      with usb1.USBContext() as context:
        try:
          handle = context.openByVendorIDAndProductID(devices[0]['vendorId'], devices[0]['productId'], skip_on_error=True)
        except usb1.USBError:
          handle = None
        if handle is not None:
          try:
            while not end_event.is_set():
              sm.update(0)
              gpu_valid = sm.alive['chestnutGpuState'] and sm.valid['chestnutGpuState']
              msg = read_chestnut_state(handle, sm['chestnutGpuState'] if gpu_valid else None)
              valid = msg.valid
              msg.valid &= not sm.seen['chestnutGpuState'] or gpu_valid
              pm.send('chestnutState', msg)
              if not valid:
                break
              end_event.wait(1 / SERVICE_LIST['chestnutState'].frequency)
          finally:
            handle.close()
    end_event.wait(1.)
