<?php
/**
 * Plugin Name: Python Simulation Dashboard
 * Description: Shortcode [py_sim_dashboard] to interact with the Flask API.
 * Version: 0.1.0
 * Author: You
 */

if (!defined('ABSPATH')) { exit; }

function pysim_enqueue_assets() {
  wp_enqueue_script('pysim-dashboard', plugins_url('pysim-dashboard.js', __FILE__), array('jquery'), '0.1.0', true);
}
add_action('wp_enqueue_scripts', 'pysim_enqueue_assets');

function pysim_shortcode_handler($atts) {
  $api_base = esc_url(get_option('pysim_api_base', 'http://localhost:8000'));
  ob_start();
  ?>
  <div id="pysim-dashboard" data-api="<?php echo $api_base; ?>">
    <div id="pysim-controls"></div>
    <button id="pysim-run">Run simulation</button>
    <pre id="pysim-status"></pre>
    <div id="pysim-plots"></div>
  </div>
  <?php
  return ob_get_clean();
}
add_shortcode('py_sim_dashboard', 'pysim_shortcode_handler'); 